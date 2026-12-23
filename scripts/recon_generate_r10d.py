"""R10-D: Global-Local Transformer → dual IP-Adapter inject → SDXL-Turbo.

Loads R10-D (or R10-A) checkpoint, encodes test F_E → (Z_E, F'_E),
predicts h_global = head(Z_E) and h_local = head(agg(F'_E)), then generates
with Generator4Embeds.generate_dual (blend / stack / scale_blend).

Offline-friendly: set SDXL_TURBO_PATH + IP_ADAPTER_PATH + HF_HUB_OFFLINE=1.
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

from models.recon_temporal import build_recon_model  # noqa: E402
from recon_common import make_generator, normalize_image_id, sdxl_seed  # noqa: E402
from recon_generate_sdxl import build_work_items, parse_subjects  # noqa: E402


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_r10d")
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
    p.add_argument("--ckpt", required=True, help="R10-D/A model_best_semantic.pth")
    p.add_argument(
        "--feature_dir",
        default=os.path.join(ROOT, "logs", "recon_cache", "features"),
    )
    p.add_argument("--out_dir", default=None)
    p.add_argument("--subjects", default="1-10")
    p.add_argument("--pool", choices=["per_subject", "mean_subjects"], default="per_subject")
    p.add_argument("--max_images", type=int, default=0)
    p.add_argument("--sdxl_steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dual_mode", choices=["blend", "stack", "scale_blend"], default="blend")
    p.add_argument("--blend", type=float, default=0.5)
    p.add_argument("--local_scale", type=float, default=0.5)
    p.add_argument(
        "--sdxl_path",
        default=os.environ.get("SDXL_TURBO_PATH", "stabilityai/sdxl-turbo"),
    )
    p.add_argument(
        "--ip_adapter_repo",
        default=os.environ.get("IP_ADAPTER_PATH", "h94/IP-Adapter"),
    )
    p.add_argument("--skip_sdxl", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "recon_sdxl_r10d", time.strftime("%Y-%m-%d-%H-%M")
    )
    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mode = blob.get("mode", "r10_d")
    l2_out = bool(blob.get("l2_out", False))
    model = build_recon_model(mode if mode.startswith("r10") else "r10_d", l2_out=l2_out)
    model.load_state_dict(blob["model"], strict=True)
    model.to(device).eval()
    logger.info("loaded %s mode=%s loss=%s val_cos=%s", args.ckpt, mode, blob.get("loss"), blob.get("val_cos"))

    eeg_test = torch.load(os.path.join(args.feature_dir, "eeg_test.pt"), weights_only=False)
    subjects = parse_subjects(args.subjects)
    work = build_work_items(eeg_test, subjects, args.pool, args.max_images)

    noise_manifest = []
    sampled = []  # (sub, keys, h_g, h_l)

    with torch.no_grad():
        for sub, keys, z_e_all, f_e_all in work:
            f_b = f_e_all.to(device)
            _pred, aux = model(f_b)
            z_e = aux["z_e"]
            f_prime = aux["f_prime"]
            h_g = model.fuse.head(z_e)
            z_l = model.fuse.agg(f_prime)
            h_l = model.fuse.head(z_l)
            if not l2_out:
                h_g = F.normalize(h_g, dim=-1)
                h_l = F.normalize(h_l, dim=-1)
            h_g, h_l = h_g.cpu(), h_l.cpu()
            for k in keys:
                noise_manifest.append({
                    "subject": sub,
                    "image_id": normalize_image_id(k),
                    "prior_seed": None,
                    "sdxl_seed": sdxl_seed(args.seed, sub, k),
                    "source": "r10d_dual",
                    "dual_mode": args.dual_mode,
                    "blend": args.blend,
                })
            torch.save(
                {
                    "keys": keys,
                    "h_global": h_g,
                    "h_local": h_l,
                    "z_e": z_e.cpu(),
                    "f_prime": f_prime.cpu(),
                    "subject": sub,
                },
                os.path.join(out_dir, "dual_embeds_sub{}.pt".format(sub)),
            )
            sampled.append((sub, keys, h_g, h_l))
            logger.info("embeds sub=%s n=%d", sub, len(keys))

    with open(os.path.join(out_dir, "noise_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(noise_manifest, f, indent=2)

    if args.skip_sdxl:
        logger.info("skip_sdxl embeds only")
        print("DONE", out_dir)
        return

    from recon_sdxl_generator import Generator4Embeds

    logger.info("load SDXL dual inject mode=%s blend=%s", args.dual_mode, args.blend)
    gen = Generator4Embeds(
        num_inference_steps=args.sdxl_steps,
        device=str(device),
        sdxl_path=args.sdxl_path,
        ip_adapter_repo=args.ip_adapter_repo,
    )
    to_tensor = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )
    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    image_root = os.path.join(data_path, "image_set")
    from recon_generate_sdxl import load_gt_tensor

    seed_map = {(m["subject"], m["image_id"]): m["sdxl_seed"] for m in noise_manifest}
    all_recons, all_gts = [], []

    for sub, keys, h_g, h_l in sampled:
        sub_dir = os.path.join(img_dir, "sub-{:02d}".format(sub))
        os.makedirs(sub_dir, exist_ok=True)
        recon_tensors = []
        for i in tqdm.tqdm(range(len(keys)), desc="r10d_sub{}".format(sub)):
            key = normalize_image_id(keys[i])
            safe = key.replace("/", "__").replace("\\", "__")
            sseed = seed_map.get((sub, key), sdxl_seed(args.seed, sub, key))
            g = make_generator(device, sseed)
            pil = gen.generate_dual(
                h_g[i : i + 1],
                h_l[i : i + 1],
                text_prompt="",
                generator=g,
                mode=args.dual_mode,
                blend=args.blend,
                local_scale=args.local_scale,
            )
            pil.save(os.path.join(sub_dir, "{:04d}_{}.png".format(i, safe)))
            recon_tensors.append(to_tensor(pil))
        recon_t = torch.stack(recon_tensors, 0)
        gt_t = load_gt_tensor(image_root, keys, size=256)
        torch.save(recon_t, os.path.join(sub_dir, "all_brain_recons.pt"))
        torch.save(gt_t, os.path.join(sub_dir, "all_images.pt"))
        with open(os.path.join(sub_dir, "keys.json"), "w") as f:
            json.dump(keys, f, indent=2)
        all_recons.append(recon_t)
        all_gts.append(gt_t)
        logger.info("saved %s n=%d", sub_dir, recon_t.shape[0])

    torch.save(torch.cat(all_recons, 0), os.path.join(out_dir, "all_brain_recons.pt"))
    torch.save(torch.cat(all_gts, 0), os.path.join(out_dir, "all_images.pt"))
    logger.info("DONE recons=%d -> %s", sum(t.shape[0] for t in all_recons), out_dir)
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
