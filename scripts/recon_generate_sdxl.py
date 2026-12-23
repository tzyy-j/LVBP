"""Stage4: EEG → diffusion prior / MLP / GT-CLIP → IP-Adapter + SDXL-Turbo.

ALWAYS empty text_prompt. Prior RNG and SDXL RNG are fully separated; per-sample
seeds are stable hashes of (base_seed, subject_id, image_id).

Usage:
  python scripts/recon_generate_sdxl.py --mode r1 \\
    --prior_ckpt logs/.../prior_best_semantic.pth \\
    --out_dir logs/recon_sdxl_r1/<ts>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings

import torch
import torch.nn.functional as F
import tqdm
from PIL import Image
from torchvision import transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_prior import PriorWithEEGCondition, normalize_mode
from recon_common import (
    get_scheduler,
    load_checkpoint_meta,
    make_generator,
    normalize_image_id,
    prior_seed,
    sdxl_seed,
)


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_sdxl")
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


def write_progress(out_dir, msg):
    with open(os.path.join(out_dir, "PROGRESS.txt"), "w", encoding="utf-8") as f:
        f.write(msg + "\n")


def find_latest_prior(mode: str) -> str:
    parent = os.path.join(ROOT, "logs", "recon_{}".format(mode))
    if not os.path.isdir(parent):
        raise FileNotFoundError(parent)
    cands = []
    for name in os.listdir(parent):
        for fname in ("prior_best_semantic.pth", "prior_best_mse.pth", "prior_best.pth"):
            p = os.path.join(parent, name, fname)
            if os.path.isfile(p):
                cands.append(p)
                break
    if not cands:
        raise FileNotFoundError("no prior checkpoint under {}".format(parent))
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def parse_subjects(spec: str):
    if "-" in spec and "," not in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


@torch.no_grad()
def sample_prior_one(
    model,
    z_e,
    f_e,
    scheduler,
    image_embed_scale,
    num_inference_steps=50,
    guidance_scale=2.0,
    generator=None,
    force_gamma_zero=False,
    force_static_query=False,
    shuffle_token_content=False,
):
    """Single-sample prior draw with dedicated generator (batch-size invariant)."""
    device = z_e.device
    model.eval()
    try:
        from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
            retrieve_timesteps,
        )

        timesteps, _ = retrieve_timesteps(scheduler, num_inference_steps, device, None)
    except Exception:
        scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = scheduler.timesteps

    fwd_kw = dict(
        force_gamma_zero=force_gamma_zero,
        force_static_query=force_static_query,
        shuffle_token_content=shuffle_token_content,
    )
    h_t = torch.randn(
        1, model.embed_dim, generator=generator, device=device, dtype=z_e.dtype
    )
    for t_val in timesteps:
        t = torch.ones(1, dtype=torch.long, device=device) * int(t_val)
        if guidance_scale == 0:
            noise_pred = model(h_t, t, z_e, f_e, drop_cond=True, **fwd_kw)
        else:
            cond = model(h_t, t, z_e, f_e, drop_cond=False, **fwd_kw)
            uncond = model(h_t, t, z_e, f_e, drop_cond=True, **fwd_kw)
            noise_pred = uncond + guidance_scale * (cond - uncond)
        # per-step noise from the same generator for reproducibility
        var_noise = torch.randn(
            h_t.shape, generator=generator, device=device, dtype=h_t.dtype
        )
        try:
            h_t = scheduler.step(
                noise_pred, int(t_val), h_t, generator=None, variance_noise=var_noise
            ).prev_sample
        except TypeError:
            h_t = scheduler.step(
                noise_pred, int(t_val), h_t, generator=generator
            ).prev_sample
    h_unit = h_t / max(float(image_embed_scale), 1e-8)
    return h_unit.squeeze(0), h_t.squeeze(0)


def load_gt_tensor(image_root: str, keys, size=256):
    tfm = transforms.Compose(
        [
            transforms.Resize(
                (size, size), interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.ToTensor(),
        ]
    )
    imgs = []
    for k in keys:
        k_norm = normalize_image_id(k)
        path = os.path.join(image_root, k_norm)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        imgs.append(tfm(Image.open(path).convert("RGB")))
    return torch.stack(imgs, 0)


def build_work_items(eeg_test, subjects, pool, max_images):
    if pool == "mean_subjects":
        from collections import defaultdict

        by_key = defaultdict(list)
        for sub in subjects:
            blob_s = eeg_test[sub]
            for i, k in enumerate(blob_s["keys"]):
                by_key[normalize_image_id(k)].append(
                    (blob_s["z_e"][i], blob_s["f_e"][i])
                )
        keys = sorted(by_key.keys())
        if max_images > 0:
            keys = keys[:max_images]
        z_list, f_list = [], []
        for k in keys:
            zs = torch.stack([t[0] for t in by_key[k]], 0).mean(0)
            fs = torch.stack([t[1] for t in by_key[k]], 0).mean(0)
            z_list.append(zs)
            f_list.append(fs)
        return [("mean", keys, torch.stack(z_list, 0), torch.stack(f_list, 0))]

    items = []
    for sub in subjects:
        blob_s = eeg_test[sub]
        keys = [normalize_image_id(k) for k in blob_s["keys"]]
        z_e = blob_s["z_e"]
        f_e = blob_s["f_e"]
        if max_images > 0:
            keys = keys[:max_images]
            z_e = z_e[:max_images]
            f_e = f_e[:max_images]
        items.append((sub, keys, z_e, f_e))
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=[
            "r1", "r2", "r2_dynamic", "r2_static", "r2_mean",
            "mlp", "mlp_st", "mlp_static", "gt_clip",
        ],
        default="r2",
    )
    p.add_argument("--prior_ckpt", default=None)
    p.add_argument(
        "--feature_dir",
        default=os.path.join(ROOT, "logs", "recon_cache", "features"),
    )
    p.add_argument("--out_dir", default=None)
    p.add_argument("--subjects", default="1-10")
    p.add_argument("--pool", choices=["per_subject", "mean_subjects"], default="per_subject")
    p.add_argument("--prior_steps", type=int, default=50)
    p.add_argument("--prior_guidance", type=float, default=2.0)
    p.add_argument("--sdxl_steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42, help="base seed for per-sample hashes")
    p.add_argument(
        "--sdxl_path",
        default=os.environ.get("SDXL_TURBO_PATH", "stabilityai/sdxl-turbo"),
    )
    p.add_argument(
        "--ip_adapter_repo",
        default=os.environ.get("IP_ADAPTER_PATH", "h94/IP-Adapter"),
    )
    p.add_argument("--max_images", type=int, default=0)
    p.add_argument("--skip_sdxl", action="store_true")
    p.add_argument("--embeds_dir", default=None)
    p.add_argument("--use_gt_clip", action="store_true")
    p.add_argument(
        "--image_embed_scale",
        type=float,
        default=None,
        help="override; default from checkpoint (legacy=1.0)",
    )
    p.add_argument("--clip_sample", type=int, default=None, help="override 0/1; default from ckpt")
    p.add_argument("--l2_normalize_pred", type=int, default=1,
                   help="L2-normalize embeds before IP-Adapter (match GT-CLIP)")
    args = p.parse_args()

    if args.use_gt_clip:
        args.mode = "gt_clip"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode_tag = args.mode
    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "recon_sdxl_{}".format(mode_tag), time.strftime("%Y-%m-%d-%H-%M")
    )
    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    image_root = os.path.join(data_path, "image_set")

    sampled = []  # (sub, keys, h_cpu)
    noise_manifest = []

    if args.mode == "gt_clip" or args.use_gt_clip:
        logger.info("use_gt_clip: load image_clip_vit_h.pt (skip prior)")
        write_progress(out_dir, "phase1_gt_clip")
        eeg_test = torch.load(
            os.path.join(args.feature_dir, "eeg_test.pt"), weights_only=False
        )
        img_emb = torch.load(
            os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False
        )
        img_emb = {normalize_image_id(k): v for k, v in img_emb.items()}
        subjects = parse_subjects(args.subjects)
        work_items = build_work_items(eeg_test, subjects, args.pool, args.max_images)
        miss = 0
        for sub, keys, _z, _f in work_items:
            hs, ok_keys = [], []
            for k in keys:
                if k not in img_emb:
                    miss += 1
                    continue
                hs.append(img_emb[k])
                ok_keys.append(k)
                noise_manifest.append({
                    "subject": sub,
                    "image_id": k,
                    "prior_seed": None,
                    "sdxl_seed": sdxl_seed(args.seed, sub, k),
                    "source": "gt_clip",
                })
            if not hs:
                continue
            h_all = torch.stack(hs, 0)
            torch.save(
                {"keys": ok_keys, "h": h_all, "subject": sub, "source": "gt_clip"},
                os.path.join(out_dir, "prior_embeds_sub{}.pt".format(sub)),
            )
            sampled.append((sub, ok_keys, h_all))
            logger.info("gt_clip subject=%s n=%d", sub, len(ok_keys))
        if miss:
            logger.warning("gt_clip missing embeds: %d", miss)
        write_progress(out_dir, "phase1_gt_clip_done")

    elif args.embeds_dir:
        emb_dir = args.embeds_dir
        logger.info("resume embeds from %s", emb_dir)
        write_progress(out_dir, "phase1_resume_from_{}".format(emb_dir))
        import glob as _glob

        files = sorted(_glob.glob(os.path.join(emb_dir, "prior_embeds_sub*.pt")))
        if not files:
            raise FileNotFoundError("no prior_embeds_sub*.pt in {}".format(emb_dir))
        for fp in files:
            blob_e = torch.load(fp, map_location="cpu", weights_only=False)
            sampled.append((blob_e["subject"], blob_e["keys"], blob_e["h"]))
            torch.save(blob_e, os.path.join(out_dir, os.path.basename(fp)))
            for k in blob_e["keys"]:
                noise_manifest.append({
                    "subject": blob_e["subject"],
                    "image_id": normalize_image_id(k),
                    "prior_seed": None,
                    "sdxl_seed": sdxl_seed(args.seed, blob_e["subject"], k),
                    "source": "embeds_dir",
                })
            logger.info("loaded %s n=%d", fp, len(blob_e["keys"]))

    elif args.mode in ("mlp", "mlp_st", "mlp_static"):
        from models.recon_mlp import build_mlp_mapper, mlp_forward, normalize_mlp_mode

        ckpt_path = args.prior_ckpt or find_latest_prior(args.mode)
        logger.info("mlp mode=%s ckpt=%s", args.mode, ckpt_path)
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_mode = normalize_mlp_mode(blob.get("mode", args.mode))
        if ckpt_mode != normalize_mlp_mode(args.mode):
            logger.warning(
                "mode mismatch: --mode=%s but ckpt mode=%s; using ckpt mode",
                args.mode, ckpt_mode,
            )
        model = build_mlp_mapper(ckpt_mode).to(device)
        model.load_state_dict(blob["model"], strict=True)
        model.eval()
        eeg_test = torch.load(
            os.path.join(args.feature_dir, "eeg_test.pt"), weights_only=False
        )
        subjects = parse_subjects(args.subjects)
        work_items = build_work_items(eeg_test, subjects, args.pool, args.max_images)
        with torch.no_grad():
            for sub, keys, z_e_all, f_e_all in work_items:
                h_all = mlp_forward(
                    model, z_e_all.to(device), f_e_all.to(device)
                ).cpu()
                for k in keys:
                    noise_manifest.append({
                        "subject": sub,
                        "image_id": k,
                        "prior_seed": None,
                        "sdxl_seed": sdxl_seed(args.seed, sub, k),
                        "source": ckpt_mode,
                    })
                torch.save(
                    {"keys": keys, "h": h_all, "subject": sub, "source": ckpt_mode},
                    os.path.join(out_dir, "prior_embeds_sub{}.pt".format(sub)),
                )
                sampled.append((sub, keys, h_all))
                logger.info("%s subject=%s n=%d", ckpt_mode, sub, len(keys))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    else:
        ckpt_path = args.prior_ckpt or find_latest_prior(
            "r2" if args.mode == "r2_dynamic" else args.mode
        )
        logger.info("prior_ckpt=%s", ckpt_path)
        logger.info("text_prompt=ALWAYS empty")
        write_progress(out_dir, "phase1_prior_sampling")

        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = load_checkpoint_meta(blob)
        if meta.get("_compat_warning"):
            warnings.warn(meta["_compat_warning"])
            logger.warning(meta["_compat_warning"])
        mode = normalize_mode(blob.get("mode", args.mode))
        scale = (
            float(args.image_embed_scale)
            if args.image_embed_scale is not None
            else float(meta["image_embed_scale"])
        )
        clip_sample = (
            bool(args.clip_sample)
            if args.clip_sample is not None
            else bool(meta["clip_sample"])
        )
        logger.info("loaded meta scale=%s clip_sample=%s mode=%s", scale, clip_sample, mode)

        model = PriorWithEEGCondition(mode=mode).to(device)
        model.load_state_dict(blob["model"], strict=True)
        model.eval()
        scheduler = get_scheduler(
            num_train_timesteps=int(meta.get("num_train_timesteps", 1000)),
            prediction_type=meta.get("prediction_type", "epsilon"),
            clip_sample=clip_sample,
        )

        eeg_test = torch.load(
            os.path.join(args.feature_dir, "eeg_test.pt"), weights_only=False
        )
        subjects = parse_subjects(args.subjects)
        work_items = build_work_items(eeg_test, subjects, args.pool, args.max_images)

        for sub, keys, z_e_all, f_e_all in work_items:
            logger.info("prior sample subject=%s n=%d", sub, len(keys))
            hs, raw_norms = [], []
            for i in tqdm.tqdm(range(len(keys)), desc="prior_sub{}".format(sub)):
                k = keys[i]
                pseed = prior_seed(args.seed, sub, k)
                gen = make_generator(device, pseed)
                z_b = z_e_all[i : i + 1].to(device=device, dtype=torch.float32)
                f_b = f_e_all[i : i + 1].to(device=device, dtype=torch.float32)
                h_u, h_raw = sample_prior_one(
                    model,
                    z_b,
                    f_b,
                    scheduler,
                    scale,
                    num_inference_steps=args.prior_steps,
                    guidance_scale=args.prior_guidance,
                    generator=gen,
                )
                hs.append(h_u.cpu())
                raw_norms.append(float(h_raw.float().norm().cpu()))
                noise_manifest.append({
                    "subject": sub,
                    "image_id": k,
                    "prior_seed": pseed,
                    "sdxl_seed": sdxl_seed(args.seed, sub, k),
                    "source": "prior",
                    "pred_raw_norm": raw_norms[-1],
                })
            h_all = torch.stack(hs, 0)
            if args.l2_normalize_pred:
                h_all = F.normalize(h_all.float(), dim=-1)
            torch.save(
                {
                    "keys": keys,
                    "h": h_all,
                    "subject": sub,
                    "image_embed_scale": scale,
                    "raw_norms": raw_norms,
                },
                os.path.join(out_dir, "prior_embeds_sub{}.pt".format(sub)),
            )
            sampled.append((sub, keys, h_all))
            write_progress(out_dir, "phase1_done_sub={}_n={}".format(sub, len(keys)))

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "noise_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(noise_manifest, f, indent=2)

    if args.skip_sdxl:
        logger.info("skip_sdxl: embeds only -> %s", out_dir)
        write_progress(out_dir, "done_embeds_only")
        print("DONE", out_dir)
        return

    write_progress(out_dir, "phase2_load_sdxl")
    try:
        from recon_sdxl_generator import Generator4Embeds
    except ImportError:
        from models.recon_sdxl_pipeline import Generator4Embeds

    logger.info("load SDXL=%s IP-Adapter=%s", args.sdxl_path, args.ip_adapter_repo)
    generator = Generator4Embeds(
        num_inference_steps=args.sdxl_steps,
        device=str(device),
        sdxl_path=args.sdxl_path,
        ip_adapter_repo=args.ip_adapter_repo,
    )

    to_tensor = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )
    all_recons, all_gts, all_keys_flat, all_subs_flat = [], [], [], []

    # index sdxl seeds
    seed_map = {(m["subject"], m["image_id"]): m["sdxl_seed"] for m in noise_manifest}

    for sub, keys, h_all in sampled:
        sub_dir = os.path.join(
            img_dir,
            "sub-{:02d}".format(sub) if isinstance(sub, int) else str(sub),
        )
        os.makedirs(sub_dir, exist_ok=True)
        logger.info("SDXL decode subject=%s n=%d", sub, len(keys))
        recon_tensors = []
        for idx in tqdm.tqdm(range(len(keys)), desc="sdxl_sub{}".format(sub)):
            key = normalize_image_id(keys[idx])
            safe = key.replace("/", "__").replace("\\", "__")
            emb_i = h_all[idx : idx + 1].reshape(1, 1024)
            if args.l2_normalize_pred:
                emb_i = F.normalize(emb_i.float(), dim=-1)
            sseed = seed_map.get((sub, key), sdxl_seed(args.seed, sub, key))
            gen = make_generator(device, sseed)
            if idx == 0:
                logger.info("first embed shape=%s sdxl_seed=%s", tuple(emb_i.shape), sseed)
            pil = generator.generate(emb_i, text_prompt="", generator=gen)
            pil.save(os.path.join(sub_dir, "{:04d}_{}.png".format(idx, safe)))
            recon_tensors.append(to_tensor(pil))
            all_keys_flat.append(key)
            all_subs_flat.append(sub)
            if (idx + 1) % 20 == 0:
                write_progress(
                    out_dir, "phase2_sub={}_i={}/{}".format(sub, idx + 1, len(keys))
                )

        recon_t = torch.stack(recon_tensors, 0)
        gt_t = load_gt_tensor(image_root, keys, size=256)
        torch.save(recon_t, os.path.join(sub_dir, "all_brain_recons.pt"))
        torch.save(gt_t, os.path.join(sub_dir, "all_images.pt"))
        with open(os.path.join(sub_dir, "keys.json"), "w") as f:
            json.dump(keys, f, indent=2)
        all_recons.append(recon_t)
        all_gts.append(gt_t)
        logger.info("saved %s n=%d", sub_dir, recon_t.shape[0])

    cat_r = torch.cat(all_recons, 0)
    cat_g = torch.cat(all_gts, 0)
    torch.save(cat_r, os.path.join(out_dir, "all_brain_recons.pt"))
    torch.save(cat_g, os.path.join(out_dir, "all_images.pt"))
    with open(os.path.join(out_dir, "keys.json"), "w") as f:
        json.dump(all_keys_flat, f, indent=2)
    with open(os.path.join(out_dir, "subjects.json"), "w") as f:
        json.dump(all_subs_flat, f, indent=2)
    logger.info("TOTAL recons=%d", cat_r.shape[0])
    write_progress(out_dir, "done n={}".format(cat_r.shape[0]))
    logger.info("=== SDXL generate DONE ===")
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
