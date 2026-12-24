"""R13.1: ensure OpenCLIP ViT-H/14 raw-image embeds exist for Things-EEG keys.

Reuses the same ViT-H encoder as SDXL IP-Adapter / recon cache.
Does NOT touch MultiFreq / RN50 features.

Outputs (default logs/recon_cache/features):
  image_clip_vit_h.pt       {rel_path: L2-normalized FloatTensor[1024]}
  image_clip_vit_h_raw.pt   {rel_path: raw encode_image (optional if --also_raw)}
  image_clip_vit_h_raw_norms.pt

Usage:
  python scripts/r13_ensure_clip_cache.py
  python scripts/r13_ensure_clip_cache.py --force --device cuda
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import tqdm
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from recon_cache_features import get_open_clip_vit_h  # noqa: E402


def collect_keys(data_path: str):
    keys = set()
    for sub in range(1, 11):
        for split in ("train", "test"):
            pt = os.path.join(
                data_path, "preprocess_data", "sub-{:02d}".format(sub), "{}.pt".format(split)
            )
            if not os.path.isfile(pt):
                continue
            blob = torch.load(pt, weights_only=False, map_location="cpu")
            for k in blob["img"][:, 0]:
                keys.add(str(k).replace("\\", "/"))
    return sorted(keys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out_dir",
        default=os.path.join(ROOT, "logs", "recon_cache", "features"),
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--force", action="store_true", help="re-extract even if cache exists")
    p.add_argument("--also_raw", action="store_true", help="also write *_raw.pt")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    image_root = os.path.join(data_path, "image_set")
    norm_path = os.path.join(args.out_dir, "image_clip_vit_h.pt")

    keys = collect_keys(data_path)
    if not keys:
        raise FileNotFoundError("no EEG image keys under {}".format(data_path))
    print("n_eeg_image_keys={}".format(len(keys)))

    if os.path.isfile(norm_path) and not args.force:
        old = torch.load(norm_path, weights_only=False, map_location="cpu")
        have = {str(k).replace("\\", "/") for k, v in old.items() if torch.is_tensor(v)}
        missing = [k for k in keys if k not in have]
        if not missing:
            print("OK: CLIP cache covers all keys ->", norm_path, "n=", len(have))
            return
        print("CLIP cache missing {} / {} keys; will fill".format(len(missing), len(keys)))
        need = missing
        base = {k: v for k, v in old.items() if torch.is_tensor(v)}
    else:
        need = keys
        base = {}

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but unavailable")
    device = torch.device(args.device)
    model, preprocess = get_open_clip_vit_h(os.path.dirname(ROOT), device)

    norm_dict = dict(base)
    raw_dict, norms = {}, {}
    with torch.no_grad():
        for i in tqdm.tqdm(range(0, len(need), args.batch_size), desc="clip_vit_h"):
            batch = need[i : i + args.batch_size]
            imgs, ok = [], []
            for k in batch:
                path = os.path.join(image_root, k)
                if not os.path.isfile(path):
                    continue
                imgs.append(preprocess(Image.open(path).convert("RGB")))
                ok.append(k)
            if not imgs:
                continue
            x = torch.stack(imgs, 0).to(device)
            feat = model.encode_image(x).float()
            n = feat.norm(dim=-1).clamp_min(1e-6)
            feat_n = feat / n.unsqueeze(-1)
            for j, k in enumerate(ok):
                norm_dict[k] = feat_n[j].cpu()
                if args.also_raw:
                    raw_dict[k] = feat[j].cpu()
                    norms[k] = float(n[j].cpu())

    torch.save(norm_dict, norm_path)
    print("saved", norm_path, "n=", len(norm_dict))
    if args.also_raw and raw_dict:
        torch.save(raw_dict, os.path.join(args.out_dir, "image_clip_vit_h_raw.pt"))
        torch.save(norms, os.path.join(args.out_dir, "image_clip_vit_h_raw_norms.pt"))
        print("saved raw+norms, n=", len(raw_dict))
    print("DONE r13 clip cache")


if __name__ == "__main__":
    main()
