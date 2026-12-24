"""R12 SDXL generation: global h_g + optional per-step dynamic residual.

Uses custom generate_ip_adapter_embeds loop (per-step image_embeds update).
Same noise_manifest / sdxl seeds across R12.1–R12.4 for fair compare.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import torch
import torch.nn.functional as F
import tqdm
from torchvision import transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_dynamic_cond import (  # noqa: E402
    DEFAULT_TURBO_TIMESTEPS,
    build_r12_model,
    normalize_r12_mode,
    pack_ip_adapter_embeds,
)
from recon_common import make_generator, normalize_image_id, sdxl_seed  # noqa: E402
from recon_generate_sdxl import build_work_items, load_gt_tensor, parse_subjects  # noqa: E402


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_r12_gen")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    fh = logging.FileHandler(os.path.join(path, "generate.log"), encoding="utf-8")
    sh = logging.StreamHandler()
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument(
        "--feature_dir",
        default=os.path.join(ROOT, "logs", "recon_cache", "features"),
    )
    p.add_argument("--out_dir", default=None)
    p.add_argument("--subjects", default="1-10")
    p.add_argument("--pool", choices=["per_subject", "mean_subjects"], default="per_subject")
    p.add_argument("--max_images", type=int, default=0)
    p.add_argument("--sdxl_steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument(
        "--sdxl_path",
        default=os.environ.get("SDXL_TURBO_PATH", "stabilityai/sdxl-turbo"),
    )
    p.add_argument(
        "--ip_adapter_repo",
        default=os.environ.get("IP_ADAPTER_PATH", "h94/IP-Adapter"),
    )
    p.add_argument("--skip_sdxl", action="store_true")
    p.add_argument("--save_step_diag", action="store_true", default=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mode = normalize_r12_mode(blob.get("mode", "r12_1"))
    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "recon_sdxl_r12", mode, time.strftime("%Y-%m-%d-%H-%M")
    )
    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "mode": mode}, f, indent=2)

    model = build_r12_model(mode, freeze_global=True, freeze_local_encoder=True)
    model.load_state_dict(blob["model"], strict=True)
    model.to(device).eval()
    logger.info(
        "loaded %s mode=%s val_cos=%s",
        args.ckpt,
        mode,
        blob.get("val_cos"),
    )

    eeg_test = torch.load(os.path.join(args.feature_dir, "eeg_test.pt"), weights_only=False)
    subjects = parse_subjects(args.subjects)
    work = build_work_items(eeg_test, subjects, args.pool, args.max_images)

    noise_manifest = []
    sampled = []  # (sub, keys, z_e, f_e)

    with torch.no_grad():
        for sub, keys, z_e_all, f_e_all in work:
            for k in keys:
                noise_manifest.append(
                    {
                        "subject": sub,
                        "image_id": normalize_image_id(k),
                        "sdxl_seed": sdxl_seed(args.seed, sub, k),
                        "source": "r12",
                        "mode": mode,
                    }
                )
            sampled.append((sub, keys, z_e_all, f_e_all))
            logger.info("queue sub=%s n=%d", sub, len(keys))

    with open(os.path.join(out_dir, "noise_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(noise_manifest, f, indent=2)

    if args.skip_sdxl:
        logger.info("skip_sdxl")
        print("DONE", out_dir)
        return

    from recon_sdxl_generator import Generator4Embeds

    gen = Generator4Embeds(
        num_inference_steps=args.sdxl_steps,
        device=str(device),
        sdxl_path=args.sdxl_path,
        ip_adapter_repo=args.ip_adapter_repo,
    )
    gen.enable_custom_ip_loop()
    to_tensor = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )
    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    image_root = os.path.join(data_path, "image_set")
    seed_map = {(m["subject"], m["image_id"]): m["sdxl_seed"] for m in noise_manifest}
    all_recons, all_gts = [], []
    all_step_diag = []

    for sub, keys, z_e_all, f_e_all in sampled:
        sub_dir = os.path.join(img_dir, "sub-{:02d}".format(sub))
        os.makedirs(sub_dir, exist_ok=True)
        recon_tensors = []
        z_e_all = z_e_all.to(device)
        f_e_all = f_e_all.to(device)
        for i in tqdm.tqdm(range(len(keys)), desc="r12_{}_sub{}".format(mode, sub)):
            key = normalize_image_id(keys[i])
            safe = key.replace("/", "__").replace("\\", "__")
            sseed = seed_map.get((sub, key), sdxl_seed(args.seed, sub, key))
            g = make_generator(device, sseed)
            z_i = z_e_all[i : i + 1]
            f_i = f_e_all[i : i + 1]
            # cache h_g once
            with torch.no_grad():
                h_g = model.global_embed(z_i)
                f_prime = (
                    model.encode_local(f_i)
                    if mode != "r12_1"
                    else None
                )

            step_diag = []

            def cond_fn(step_i, t, _hg=h_g, _fp=f_prime):
                # Use cached h_g / F'_E — only DynamicCond runs per step (no R10 re-encode).
                t_scalar = t
                if torch.is_tensor(t_scalar):
                    t_b = t_scalar.reshape(-1)[:1].to(device=device, dtype=torch.long)
                    if t_b.numel() == 0:
                        t_b = torch.tensor(
                            [DEFAULT_TURBO_TIMESTEPS[min(step_i, 3)]],
                            device=device,
                            dtype=torch.long,
                        )
                else:
                    t_b = torch.tensor([int(t_scalar)], device=device, dtype=torch.long)
                with torch.no_grad():
                    if mode == "r12_1" or _fp is None:
                        h_t, aux = model.fuse_cached(_hg, None, t=None)
                    else:
                        h_t, aux = model.fuse_cached(
                            _hg, _fp, t=t_b.expand(_hg.shape[0])
                        )
                if args.save_step_diag:
                    row = {
                        "subject": sub,
                        "image_id": key,
                        "step": int(step_i),
                        "t": int(t_b[0].item()),
                        "h_g_norm": float(_hg.float().norm(dim=-1).mean().cpu()),
                        "h_t_norm": float(h_t.float().norm(dim=-1).mean().cpu()),
                        "cos_ht_hg": float(
                            F.cosine_similarity(h_t.float(), _hg.float(), dim=-1)
                            .mean()
                            .cpu()
                        ),
                    }
                    if aux.get("gamma") is not None:
                        row["gamma"] = float(aux["gamma"].float().mean().cpu())
                        row["h_l_norm"] = float(aux["h_l"].float().norm(dim=-1).mean().cpu())
                        row["res_ratio"] = float(
                            (
                                (aux["gamma"] * aux["h_l"]).norm(dim=-1)
                                / aux["h_g"].norm(dim=-1).clamp_min(1e-6)
                            )
                            .mean()
                            .cpu()
                        )
                    if aux.get("attn") is not None:
                        row["attn"] = aux["attn"].float().mean(0).cpu().tolist()
                    step_diag.append(row)
                # Keep (B,1,1024) — never squeeze to (1024,) (IP-Adapter crash)
                return pack_ip_adapter_embeds(h_t, device=device, dtype=gen.dtype)

            pil = gen.generate_dynamic(
                cond_fn, text_prompt="", generator=g, step_diagnostics=[]
            )
            pil.save(os.path.join(sub_dir, "{:04d}_{}.png".format(i, safe)))
            recon_tensors.append(to_tensor(pil))
            if step_diag:
                all_step_diag.extend(step_diag)

        recon_t = torch.stack(recon_tensors, 0)
        gt_t = load_gt_tensor(image_root, keys, size=256)
        torch.save(recon_t, os.path.join(sub_dir, "all_brain_recons.pt"))
        torch.save(gt_t, os.path.join(sub_dir, "all_images.pt"))
        with open(os.path.join(sub_dir, "keys.json"), "w") as f:
            json.dump(keys, f, indent=2)
        all_recons.append(recon_t)
        all_gts.append(gt_t)
        logger.info("saved %s n=%d", sub_dir, recon_t.shape[0])

    if all_step_diag:
        with open(os.path.join(out_dir, "step_diagnostics.json"), "w", encoding="utf-8") as f:
            json.dump(all_step_diag[:5000], f, indent=2)  # cap size
        logger.info("wrote step_diagnostics n=%d", len(all_step_diag))

    torch.save(torch.cat(all_recons, 0), os.path.join(out_dir, "all_brain_recons.pt"))
    torch.save(torch.cat(all_gts, 0), os.path.join(out_dir, "all_images.pt"))
    logger.info("DONE recons=%d -> %s", sum(t.shape[0] for t in all_recons), out_dir)
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
