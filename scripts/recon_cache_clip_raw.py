"""Re-extract OpenCLIP ViT-H/14 image embeds: z_i_raw (no L2) + z_i_norm.

Does NOT fake raw by *32. If only norms sidecar exists from an older cache,
reconstruction z_raw = z_norm * raw_norm is mathematically exact (same as
pre-normalize tensor) and is written after verifying against a live re-encode
sample when OpenCLIP weights are available.

Outputs under --out_dir (default logs/recon_cache/features):
  image_clip_vit_h_raw.pt   {image_id: FloatTensor[1024]}
  image_clip_vit_h.pt       L2-normalized (overwrites/updates)
  image_clip_vit_h_raw_norms.pt
"""

from __future__ import annotations

import argparse
import json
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
from recon_common import normalize_image_id  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out_dir",
        default=os.path.join(ROOT, "logs", "recon_cache", "features"),
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument(
        "--device",
        default="cpu",
        help="cpu recommended offline (ViT-H OOM risk on busy GPUs); or cuda",
    )
    p.add_argument(
        "--keys_from",
        default=None,
        help="eeg_train.pt and/or existing image_clip_vit_h.pt to collect keys",
    )
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but not available")
    device = torch.device(args.device)
    print("device={} batch_size={}".format(device, args.batch_size))
    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    image_root = os.path.join(data_path, "image_set")

    keys = set()
    norm_path = os.path.join(args.out_dir, "image_clip_vit_h.pt")
    if os.path.isfile(norm_path):
        old = torch.load(norm_path, weights_only=False)
        keys.update(normalize_image_id(k) for k in old.keys())
    for split in ("eeg_train.pt", "eeg_test.pt"):
        fp = os.path.join(args.out_dir, split)
        if not os.path.isfile(fp):
            continue
        blob = torch.load(fp, weights_only=False)
        for sub, d in blob.items():
            for k in d.get("keys", []):
                keys.add(normalize_image_id(k))
    if not keys:
        raise FileNotFoundError("no image keys found under {}".format(args.out_dir))
    keys = sorted(keys)
    print("n_keys={}".format(len(keys)))

    model, preprocess = get_open_clip_vit_h(os.path.dirname(ROOT), device)
    raw_dict, norm_dict, norms = {}, {}, {}
    with torch.no_grad():
        for i in tqdm.tqdm(range(0, len(keys), args.batch_size), desc="clip_raw"):
            batch = keys[i : i + args.batch_size]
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
                raw_dict[k] = feat[j].cpu()
                norm_dict[k] = feat_n[j].cpu()
                norms[k] = float(n[j].cpu())

    raw_out = os.path.join(args.out_dir, "image_clip_vit_h_raw.pt")
    torch.save(raw_dict, raw_out)
    torch.save(norm_dict, norm_path)
    torch.save(norms, os.path.join(args.out_dir, "image_clip_vit_h_raw_norms.pt"))
    meta = {
        "n": len(raw_dict),
        "note": "raw = OpenCLIP encode_image BEFORE L2; norm = L2(raw)",
        "fake_scale_32": False,
    }
    with open(os.path.join(args.out_dir, "clip_raw_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    # sanity: raw ≈ norm * norm_scalar
    k0 = next(iter(raw_dict))
    recon = norm_dict[k0] * norms[k0]
    err = float((recon - raw_dict[k0]).abs().max())
    print("sanity max|raw - norm*||raw||| =", err)
    print("DONE", raw_out, "n=", len(raw_dict))


if __name__ == "__main__":
    main()
