"""Reconstruction metrics (MindEye-style) with per-subject protocol.

Each subject is scored on their own 200 images (no cross-subject negatives).
Saves metrics_per_subject.csv and metrics_summary.csv (Mean±Std).

Usage:
  # flat tensors (legacy pooled; set --subjects_json to split)
  python scripts/recon_eval_metrics.py \\
    --recon_pt logs/recon_sdxl_r2/<ts>/all_brain_recons.pt \\
    --gt_pt    logs/recon_sdxl_r2/<ts>/all_images.pt \\
    --subjects_json logs/recon_sdxl_r2/<ts>/subjects.json \\
    --out_dir  logs/recon_sdxl_r2/<ts>

  # per-subject folders (preferred)
  python scripts/recon_eval_metrics.py --recon_dir logs/recon_sdxl_r2/<ts>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict


def _check_deps():
    missing = []
    for mod, pip_name in [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("skimage", "scikit-image"),
        ("tqdm", "tqdm"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pip_name)
    has_clip = False
    try:
        import clip  # noqa: F401

        has_clip = True
    except ImportError:
        try:
            import open_clip  # noqa: F401

            has_clip = True
        except ImportError:
            pass
    if not has_clip:
        missing.append("openai-clip")
    if missing:
        req = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "requirements-recon.txt",
        )
        print("ERROR: missing packages:", ", ".join(missing), file=sys.stderr)
        print("Install: pip install -r {}".format(req), file=sys.stderr)
        sys.exit(2)


_check_deps()

import numpy as np
import pandas as pd
import scipy as sp
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

METRIC_NAMES = [
    "PixCorr",
    "SSIM",
    "AlexNet(2)",
    "AlexNet(5)",
    "InceptionV3",
    "CLIP",
    "EffNet-B",
    "SwAV",
]


def _resize_batch_cpu(imgs, size):
    outs = []
    bs = 64
    for i in range(0, imgs.shape[0], bs):
        outs.append(
            F.interpolate(
                imgs[i : i + bs].float(),
                size=size,
                mode="bilinear",
                align_corners=False,
            )
        )
    return torch.cat(outs, 0)


@torch.no_grad()
def _extract_feats(imgs_cpu, model, preprocess, device, batch_size, feature_layer=None):
    feats = []
    n = imgs_cpu.shape[0]
    for i in range(0, n, batch_size):
        batch = imgs_cpu[i : i + batch_size]
        x = torch.stack([preprocess(img) for img in batch], dim=0).to(device)
        out = model(x)
        f = out if feature_layer is None else out[feature_layer]
        feats.append(f.float().flatten(1).cpu())
        del x, out, f
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return torch.cat(feats, 0).numpy()


def two_way_from_feats(reals: np.ndarray, preds: np.ndarray) -> float:
    """MindEye 2-way identification from feature matrices (N, D)."""
    n = len(reals)
    if n < 2:
        return float("nan")
    r = np.corrcoef(reals, preds)
    r = r[:n, n:]
    congruents = np.diag(r)
    success = r < congruents
    success_cnt = np.sum(success, 0)
    return float(np.mean(success_cnt) / (n - 1))


def compute_pixcorr_ssim(recons, images):
    from skimage.color import rgb2gray
    from skimage.metrics import structural_similarity as ssim_fn

    n = recons.shape[0]
    corrsum = 0.0
    ssim_scores = []
    for i in range(n):
        gt = F.interpolate(
            images[i : i + 1], size=425, mode="bilinear", align_corners=False
        )
        rec = F.interpolate(
            recons[i : i + 1], size=425, mode="bilinear", align_corners=False
        )
        corrsum += np.corrcoef(gt.reshape(-1).numpy(), rec.reshape(-1).numpy())[0, 1]
        gt_np = gt.permute(0, 2, 3, 1).numpy()[0]
        rec_np = rec.permute(0, 2, 3, 1).numpy()[0]
        ssim_scores.append(
            ssim_fn(
                rgb2gray(rec_np),
                rgb2gray(gt_np),
                channel_axis=None,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
                data_range=1.0,
            )
        )
    return float(corrsum / n), float(np.mean(ssim_scores))


def compute_all_metrics(recons, images, device, batch_size, cache=None):
    """Return dict of 8 metrics for one subject block."""
    n = recons.shape[0]
    recons = recons.float().clamp(0, 1)
    images = images.float().clamp(0, 1)
    if images.shape[-1] != 256:
        images = _resize_batch_cpu(images, 256)
        recons = _resize_batch_cpu(recons, 256)

    pixcorr, ssim_val = compute_pixcorr_ssim(recons, images)
    bs = batch_size
    use_cuda = device.type == "cuda"

    # AlexNet
    from torchvision.models import alexnet, AlexNet_Weights

    if cache is None or "alex" not in cache:
        alex_model = create_feature_extractor(
            alexnet(weights=AlexNet_Weights.IMAGENET1K_V1),
            return_nodes=["features.4", "features.11"],
        ).to(device)
        alex_model.eval().requires_grad_(False)
        if cache is not None:
            cache["alex"] = alex_model
    else:
        alex_model = cache["alex"]
    alex_pre = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    alexnet2 = two_way_from_feats(
        _extract_feats(images, alex_model, alex_pre, device, bs, "features.4"),
        _extract_feats(recons, alex_model, alex_pre, device, bs, "features.4"),
    )
    alexnet5 = two_way_from_feats(
        _extract_feats(images, alex_model, alex_pre, device, bs, "features.11"),
        _extract_feats(recons, alex_model, alex_pre, device, bs, "features.11"),
    )

    # Inception
    from torchvision.models import inception_v3, Inception_V3_Weights

    if cache is None or "inc" not in cache:
        inception_model = create_feature_extractor(
            inception_v3(weights=Inception_V3_Weights.DEFAULT), return_nodes=["avgpool"]
        ).to(device)
        inception_model.eval().requires_grad_(False)
        if cache is not None:
            cache["inc"] = inception_model
    else:
        inception_model = cache["inc"]
    inc_pre = transforms.Compose(
        [
            transforms.Resize(342, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    inception = two_way_from_feats(
        _extract_feats(images, inception_model, inc_pre, device, bs, "avgpool"),
        _extract_feats(recons, inception_model, inc_pre, device, bs, "avgpool"),
    )

    # CLIP
    if cache is None or "clip_encode" not in cache:
        try:
            import clip

            clip_model, _ = clip.load("ViT-L/14", device=device)
            clip_encode = clip_model.encode_image
        except Exception:
            import open_clip

            clip_model, _, _ = open_clip.create_model_and_transforms(
                "ViT-L-14", pretrained="openai", device=str(device)
            )
            clip_encode = clip_model.encode_image
        if cache is not None:
            cache["clip_encode"] = clip_encode
            cache["clip_model"] = clip_model
    else:
        clip_encode = cache["clip_encode"]
    clip_pre = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ]
    )
    clip_score = two_way_from_feats(
        _extract_feats(images, clip_encode, clip_pre, device, bs, None),
        _extract_feats(recons, clip_encode, clip_pre, device, bs, None),
    )

    # EffNet
    from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights

    if cache is None or "eff" not in cache:
        eff_model = create_feature_extractor(
            efficientnet_b1(weights=EfficientNet_B1_Weights.DEFAULT),
            return_nodes=["avgpool"],
        ).to(device)
        eff_model.eval().requires_grad_(False)
        if cache is not None:
            cache["eff"] = eff_model
    else:
        eff_model = cache["eff"]
    eff_pre = transforms.Compose(
        [
            transforms.Resize(255, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    gt = _extract_feats(images, eff_model, eff_pre, device, bs, "avgpool")
    fake = _extract_feats(recons, eff_model, eff_pre, device, bs, "avgpool")
    effnet = float(
        np.array([sp.spatial.distance.correlation(gt[i], fake[i]) for i in range(n)]).mean()
    )

    # SwAV
    if cache is None or "swav" not in cache:
        swav_model = torch.hub.load("facebookresearch/swav:main", "resnet50")
        swav_model = create_feature_extractor(swav_model, return_nodes=["avgpool"]).to(device)
        swav_model.eval().requires_grad_(False)
        if cache is not None:
            cache["swav"] = swav_model
    else:
        swav_model = cache["swav"]
    swav_pre = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    gt = _extract_feats(images, swav_model, swav_pre, device, bs, "avgpool")
    fake = _extract_feats(recons, swav_model, swav_pre, device, bs, "avgpool")
    swav = float(
        np.array([sp.spatial.distance.correlation(gt[i], fake[i]) for i in range(n)]).mean()
    )

    return {
        "PixCorr": pixcorr,
        "SSIM": ssim_val,
        "AlexNet(2)": alexnet2,
        "AlexNet(5)": alexnet5,
        "InceptionV3": inception,
        "CLIP": clip_score,
        "EffNet-B": effnet,
        "SwAV": swav,
        "n": n,
    }


def discover_subject_blocks(recon_dir):
    """Yield (subject, recon_t, gt_t, keys) from images/sub-XX/."""
    img_root = os.path.join(recon_dir, "images")
    if not os.path.isdir(img_root):
        return []
    blocks = []
    for name in sorted(os.listdir(img_root)):
        sub_dir = os.path.join(img_root, name)
        if not os.path.isdir(sub_dir):
            continue
        rp = os.path.join(sub_dir, "all_brain_recons.pt")
        gp = os.path.join(sub_dir, "all_images.pt")
        if not (os.path.isfile(rp) and os.path.isfile(gp)):
            continue
        keys = None
        kp = os.path.join(sub_dir, "keys.json")
        if os.path.isfile(kp):
            with open(kp, "r", encoding="utf-8") as f:
                keys = json.load(f)
        # parse subject id
        if name.startswith("sub-"):
            try:
                sub = int(name.split("-")[1])
            except Exception:
                sub = name
        else:
            sub = name
        blocks.append(
            (
                sub,
                torch.load(rp, map_location="cpu", weights_only=False),
                torch.load(gp, map_location="cpu", weights_only=False),
                keys,
            )
        )
    return blocks


def split_flat_by_subjects(recons, gts, subjects, keys=None):
    """Split concatenated tensors using subjects list (same length)."""
    assert len(subjects) == recons.shape[0] == gts.shape[0]
    by = defaultdict(list)
    for i, s in enumerate(subjects):
        by[s].append(i)
    blocks = []
    for s in sorted(by.keys(), key=lambda x: (isinstance(x, str), x)):
        idx = by[s]
        k = [keys[i] for i in idx] if keys is not None else None
        blocks.append((s, recons[idx], gts[idx], k))
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon_pt", default=None)
    ap.add_argument("--gt_pt", default=None)
    ap.add_argument("--recon_dir", default=None, help="SDXL out dir with images/sub-XX/")
    ap.add_argument("--subjects_json", default=None)
    ap.add_argument("--keys_json", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument(
        "--pooled",
        action="store_true",
        help="also compute legacy pooled 2000-image metrics",
    )
    args = ap.parse_args()

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    if args.recon_dir:
        out_dir = args.out_dir or args.recon_dir
        blocks = discover_subject_blocks(args.recon_dir)
        if not blocks and args.recon_pt is None:
            # try flat files inside recon_dir
            rp = os.path.join(args.recon_dir, "all_brain_recons.pt")
            gp = os.path.join(args.recon_dir, "all_images.pt")
            if os.path.isfile(rp) and os.path.isfile(gp):
                args.recon_pt, args.gt_pt = rp, gp
                sj = os.path.join(args.recon_dir, "subjects.json")
                kj = os.path.join(args.recon_dir, "keys.json")
                if os.path.isfile(sj):
                    args.subjects_json = sj
                if os.path.isfile(kj):
                    args.keys_json = kj
            else:
                raise FileNotFoundError("no per-subject or flat tensors in {}".format(args.recon_dir))
    else:
        out_dir = args.out_dir or (
            os.path.dirname(os.path.abspath(args.recon_pt)) if args.recon_pt else "."
        )
        blocks = []

    if not blocks and args.recon_pt and args.gt_pt:
        recons = torch.load(args.recon_pt, map_location="cpu", weights_only=False)
        gts = torch.load(args.gt_pt, map_location="cpu", weights_only=False)
        n = min(recons.shape[0], gts.shape[0])
        recons, gts = recons[:n], gts[:n]
        subjects = None
        keys = None
        if args.subjects_json and os.path.isfile(args.subjects_json):
            with open(args.subjects_json, "r", encoding="utf-8") as f:
                subjects = json.load(f)[:n]
        elif args.recon_dir:
            sj = os.path.join(args.recon_dir or out_dir, "subjects.json")
            if os.path.isfile(sj):
                with open(sj, "r", encoding="utf-8") as f:
                    subjects = json.load(f)[:n]
        if args.keys_json and os.path.isfile(args.keys_json):
            with open(args.keys_json, "r", encoding="utf-8") as f:
                keys = json.load(f)[:n]
        if subjects is not None and len(subjects) == n:
            blocks = split_flat_by_subjects(recons, gts, subjects, keys)
        else:
            # fallback: assume 10 subjects × equal split
            if n % 10 == 0:
                per = n // 10
                print("WARNING: no subjects.json; assuming 10 equal blocks of {}".format(per))
                for s in range(1, 11):
                    a, b = (s - 1) * per, s * per
                    blocks.append((s, recons[a:b], gts[a:b], None))
            else:
                blocks = [("all", recons, gts, keys)]

    os.makedirs(out_dir, exist_ok=True)
    print("device=", device, "n_subjects=", len(blocks))

    cache = {}
    rows = []
    for sub, recon_t, gt_t, keys in tqdm(blocks, desc="subjects"):
        # alignment check
        if recon_t.shape[0] != gt_t.shape[0]:
            raise ValueError("subject {} recon/gt length mismatch".format(sub))
        if keys is not None and len(keys) != recon_t.shape[0]:
            raise ValueError("subject {} keys length mismatch".format(sub))
        m = compute_all_metrics(recon_t, gt_t, device, args.batch_size, cache=cache)
        m["subject"] = sub
        rows.append(m)
        print(
            "sub={} n={} CLIP={:.4f} Inception={:.4f} PixCorr={:.4f}".format(
                sub, m["n"], m["CLIP"], m["InceptionV3"], m["PixCorr"]
            )
        )

    df = pd.DataFrame(rows)
    # reorder
    cols = ["subject", "n"] + METRIC_NAMES
    df = df[[c for c in cols if c in df.columns]]
    per_path = os.path.join(out_dir, "metrics_per_subject.csv")
    df.to_csv(per_path, index=False)
    print("saved", per_path)

    summary_rows = []
    for name in METRIC_NAMES:
        vals = df[name].astype(float)
        summary_rows.append(
            {
                "Metric": name,
                "Mean": float(vals.mean()),
                "Std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "Value": float(vals.mean()),  # legacy column
            }
        )
    sdf = pd.DataFrame(summary_rows)
    sum_path = os.path.join(out_dir, "metrics_summary.csv")
    sdf.to_csv(sum_path, sep="\t", index=False)
    # legacy metrics.csv = mean only
    legacy = pd.DataFrame({"Metric": sdf["Metric"], "Value": sdf["Mean"]})
    legacy.to_csv(os.path.join(out_dir, "metrics.csv"), sep="\t", index=False)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(
            {
                "per_subject": rows,
                "summary": {r["Metric"]: {"mean": r["Mean"], "std": r["Std"]} for r in summary_rows},
            },
            f,
            indent=2,
        )
    print(sdf.to_string(index=False))
    print("saved", sum_path)

    if args.pooled and len(blocks) > 1:
        all_r = torch.cat([b[1] for b in blocks], 0)
        all_g = torch.cat([b[2] for b in blocks], 0)
        pooled = compute_all_metrics(all_r, all_g, device, args.batch_size, cache=cache)
        with open(os.path.join(out_dir, "metrics_pooled_legacy.json"), "w") as f:
            json.dump(pooled, f, indent=2)
        print("pooled_legacy", pooled)


if __name__ == "__main__":
    main()
