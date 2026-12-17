"""Stage4: EEG → diffusion prior → IP-Adapter + SDXL-Turbo images.

From EEG_Image_decode (custom_pipeline.Generator4Embeds + diffusion_prior.Pipe.generate).
ALWAYS empty text_prompt (no caption into IP-Adapter / SDXL).

Two phases (VRAM-friendly):
  1) sample CLIP embeds with prior, free prior
  2) load SDXL+IP-Adapter, decode images

Usage:
  python scripts/recon_generate_sdxl.py --mode r2 \\
    --prior_ckpt logs/recon_r2/<ts>/prior_best.pth \\
    --feature_dir logs/recon_cache/features \\
    --out_dir logs/recon_sdxl_r2/<ts>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import torch
import tqdm
from PIL import Image
from torchvision import transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_prior import PriorWithEEGCondition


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
        p = os.path.join(parent, name, "prior_best.pth")
        if os.path.isfile(p):
            cands.append(p)
    if not cands:
        raise FileNotFoundError("no prior_best.pth under {}".format(parent))
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def parse_subjects(spec: str):
    if "-" in spec and "," not in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


@torch.no_grad()
def sample_prior_embeds(
    model: PriorWithEEGCondition,
    z_e: torch.Tensor,
    f_e: torch.Tensor,
    scheduler,
    num_inference_steps: int = 50,
    guidance_scale: float = 2.0,
    generator=None,
):
    device = z_e.device
    model.eval()
    N = z_e.shape[0]
    try:
        from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
            retrieve_timesteps,
        )

        timesteps, _ = retrieve_timesteps(
            scheduler, num_inference_steps, device, None
        )
    except Exception:
        scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = scheduler.timesteps

    h_t = torch.randn(
        N, model.embed_dim, generator=generator, device=device, dtype=z_e.dtype
    )
    for t_val in timesteps:
        t = torch.ones(N, dtype=torch.long, device=device) * int(t_val)
        if guidance_scale == 0:
            noise_pred = model(h_t, t, z_e, f_e, drop_cond=True)
        else:
            noise_pred_cond = model(h_t, t, z_e, f_e, drop_cond=False)
            noise_pred_uncond = model(h_t, t, z_e, f_e, drop_cond=True)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_cond - noise_pred_uncond
            )
        h_t = scheduler.step(
            noise_pred, int(t_val), h_t, generator=generator
        ).prev_sample
    return h_t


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
        k_norm = str(k).replace("\\", "/")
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
                by_key[k].append((blob_s["z_e"][i], blob_s["f_e"][i]))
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
        keys = list(blob_s["keys"])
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
    p.add_argument("--mode", choices=["r1", "r2"], default="r2")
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
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_prior", type=int, default=32)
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
    p.add_argument(
        "--embeds_dir",
        default=None,
        help="If set, skip phase1 and load prior_embeds_sub*.pt from this dir",
    )
    p.add_argument(
        "--use_gt_clip",
        action="store_true",
        help="R3.6 upper bound: skip prior; feed GT OpenCLIP embeds from image_clip_vit_h.pt",
    )
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode_tag = "gt_clip" if args.use_gt_clip else args.mode
    out_dir = args.out_dir or os.path.join(
        ROOT,
        "logs",
        "recon_sdxl_{}".format(mode_tag),
        time.strftime("%Y-%m-%d-%H-%M"),
    )
    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    image_root = os.path.join(data_path, "image_set")
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    sampled = []  # list of (sub, keys, h_cpu)

    if args.use_gt_clip:
        # -------- R3.6: GT CLIP embeds (no prior) --------
        logger.info("use_gt_clip: load image_clip_vit_h.pt (skip prior)")
        write_progress(out_dir, "phase1_gt_clip")
        eeg_test = torch.load(
            os.path.join(args.feature_dir, "eeg_test.pt"), weights_only=False
        )
        img_emb = torch.load(
            os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False
        )
        subjects = parse_subjects(args.subjects)
        work_items = build_work_items(eeg_test, subjects, args.pool, args.max_images)
        miss = 0
        for sub, keys, _z, _f in work_items:
            hs = []
            ok_keys = []
            for k in keys:
                if k not in img_emb:
                    miss += 1
                    continue
                hs.append(img_emb[k])
                ok_keys.append(k)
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
        # -------- Resume phase1 embeds --------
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
            # copy into current out_dir
            torch.save(blob_e, os.path.join(out_dir, os.path.basename(fp)))
            logger.info("loaded %s n=%d", fp, len(blob_e["keys"]))
    else:
        ckpt_path = args.prior_ckpt or find_latest_prior(args.mode)
        logger.info("prior_ckpt=%s", ckpt_path)
        logger.info("text_prompt=ALWAYS empty")
        write_progress(out_dir, "phase1_prior_sampling")

        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mode = blob.get("mode", args.mode)
        model = PriorWithEEGCondition(mode=mode).to(device)
        model.load_state_dict(blob["model"], strict=True)
        model.eval()

        from diffusers.schedulers import DDPMScheduler

        scheduler = DDPMScheduler(num_train_timesteps=1000)

        eeg_test = torch.load(
            os.path.join(args.feature_dir, "eeg_test.pt"), weights_only=False
        )
        subjects = parse_subjects(args.subjects)
        work_items = build_work_items(eeg_test, subjects, args.pool, args.max_images)

        # -------- Phase 1: prior → CLIP embeds (cpu) --------
        for sub, keys, z_e_all, f_e_all in work_items:
            logger.info("prior sample subject=%s n=%d", sub, len(keys))
            hs = []
            for start in tqdm.tqdm(
                range(0, len(keys), args.batch_prior), desc="prior_sub{}".format(sub)
            ):
                end = min(start + args.batch_prior, len(keys))
                z_b = z_e_all[start:end].to(device=device, dtype=torch.float32)
                f_b = f_e_all[start:end].to(device=device, dtype=torch.float32)
                h = sample_prior_embeds(
                    model,
                    z_b,
                    f_b,
                    scheduler,
                    num_inference_steps=args.prior_steps,
                    guidance_scale=args.prior_guidance,
                    generator=gen,
                )
                hs.append(h.detach().cpu())
            h_all = torch.cat(hs, 0)
            torch.save(
                {"keys": keys, "h": h_all, "subject": sub},
                os.path.join(out_dir, "prior_embeds_sub{}.pt".format(sub)),
            )
            sampled.append((sub, keys, h_all))
            write_progress(out_dir, "phase1_done_sub={}_n={}".format(sub, len(keys)))

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.skip_sdxl:
        logger.info("skip_sdxl: embeds only -> %s", out_dir)
        write_progress(out_dir, "done_embeds_only")
        print("DONE", out_dir)
        return

    # -------- Phase 2: SDXL + IP-Adapter (empty text) --------
    write_progress(out_dir, "phase2_load_sdxl")
    # Prefer scripts/ module (always sync with scripts/); fallback to models/
    try:
        from recon_sdxl_generator import Generator4Embeds
    except ImportError:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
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
    all_recons, all_gts, all_keys_flat = [], [], []

    for sub, keys, h_all in sampled:
        sub_dir = os.path.join(
            img_dir,
            "sub-{:02d}".format(sub) if isinstance(sub, int) else str(sub),
        )
        os.makedirs(sub_dir, exist_ok=True)
        logger.info("SDXL decode subject=%s n=%d", sub, len(keys))
        recon_tensors = []
        for idx in tqdm.tqdm(range(len(keys)), desc="sdxl_sub{}".format(sub)):
            key = keys[idx]
            safe = str(key).replace("/", "__").replace("\\", "__")
            # ALWAYS empty text — user requirement
            # keep batch dim: (1, 1024), never h_all[idx] which is (1024,)
            emb_i = h_all[idx : idx + 1].reshape(1, 1024)
            if idx == 0:
                logger.info("first embed shape=%s", tuple(emb_i.shape))
            pil = generator.generate(emb_i, text_prompt="", generator=gen)
            pil.save(os.path.join(sub_dir, "{:04d}_{}.png".format(idx, safe)))
            recon_tensors.append(to_tensor(pil))
            all_keys_flat.append(key)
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
    logger.info("TOTAL recons=%d", cat_r.shape[0])
    write_progress(out_dir, "done n={}".format(cat_r.shape[0]))
    logger.info("=== SDXL generate DONE ===")
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
