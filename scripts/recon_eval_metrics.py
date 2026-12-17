"""Reconstruction metrics — same set as EEG_Image_decode Reconstruction_Metrics_ATM.ipynb
(MindEye-style): PixCorr, SSIM, AlexNet(2/5), InceptionV3, CLIP, EffNet-B, SwAV.

Memory-safe: images stay on CPU; neural nets run in small GPU batches.

Usage:
  python scripts/recon_eval_metrics.py \\
    --recon_pt logs/recon_sdxl_r2/<ts>/all_brain_recons.pt \\
    --gt_pt    logs/recon_sdxl_r2/<ts>/all_images.pt \\
    --out_dir  logs/recon_sdxl_r2/<ts>
"""

from __future__ import annotations

import argparse
import json
import os
import sys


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
        print(
            "Install ALL recon deps once:\n  pip install -r {}".format(req),
            file=sys.stderr,
        )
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


def _resize_batch_cpu(imgs, size):
    """Resize NCHW tensor on CPU in chunks to avoid huge temps."""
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
    """Run model on CPU tensors in GPU batches; return (N, D) float32 numpy."""
    feats = []
    n = imgs_cpu.shape[0]
    for i in range(0, n, batch_size):
        batch = imgs_cpu[i : i + batch_size]
        # preprocess each image (Resize/Normalize expect single or batch CHW/NCHW)
        x = torch.stack([preprocess(img) for img in batch], dim=0).to(device)
        out = model(x)
        if feature_layer is None:
            f = out
        else:
            f = out[feature_layer]
        feats.append(f.float().flatten(1).cpu())
        del x, out, f
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return torch.cat(feats, 0).numpy()


def two_way_from_feats(reals: np.ndarray, preds: np.ndarray) -> float:
    """MindEye 2-way identification from feature matrices (N, D)."""
    r = np.corrcoef(reals, preds)
    r = r[: len(reals), len(reals) :]
    congruents = np.diag(r)
    success = r < congruents
    success_cnt = np.sum(success, 0)
    return float(np.mean(success_cnt) / (len(reals) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon_pt", required=True)
    ap.add_argument("--gt_pt", required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.recon_pt))
    os.makedirs(out_dir, exist_ok=True)

    all_brain_recons = torch.load(args.recon_pt, map_location="cpu", weights_only=False)
    all_images = torch.load(args.gt_pt, map_location="cpu", weights_only=False)
    if all_brain_recons.ndim != 4 or all_images.ndim != 4:
        raise ValueError("expect NCHW tensors")
    n = min(all_brain_recons.shape[0], all_images.shape[0])
    all_brain_recons = all_brain_recons[:n].float().clamp(0, 1)
    all_images = all_images[:n].float().clamp(0, 1)
    if all_images.shape[-1] != 256:
        all_images = _resize_batch_cpu(all_images, 256)
        all_brain_recons = _resize_batch_cpu(all_brain_recons, 256)
    print("n=", n, "recon", tuple(all_brain_recons.shape), "gt", tuple(all_images.shape))
    print("device=", device, "batch_size=", args.batch_size)

    # ---- PixCorr (CPU, batched resize) ----
    corrsum = 0.0
    for i in tqdm(range(n), desc="PixCorr"):
        gt = F.interpolate(
            all_images[i : i + 1], size=425, mode="bilinear", align_corners=False
        ).reshape(-1).numpy()
        rec = F.interpolate(
            all_brain_recons[i : i + 1], size=425, mode="bilinear", align_corners=False
        ).reshape(-1).numpy()
        corrsum += np.corrcoef(gt, rec)[0, 1]
    pixcorr = float(corrsum / n)
    print("PixCorr", pixcorr)

    # ---- SSIM (CPU) ----
    from skimage.color import rgb2gray
    from skimage.metrics import structural_similarity as ssim_fn

    ssim_scores = []
    for i in tqdm(range(n), desc="SSIM"):
        gt = (
            F.interpolate(
                all_images[i : i + 1], size=425, mode="bilinear", align_corners=False
            )
            .permute(0, 2, 3, 1)
            .numpy()[0]
        )
        rec = (
            F.interpolate(
                all_brain_recons[i : i + 1],
                size=425,
                mode="bilinear",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .numpy()[0]
        )
        ssim_scores.append(
            ssim_fn(
                rgb2gray(rec),
                rgb2gray(gt),
                channel_axis=None,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
                data_range=1.0,
            )
        )
    ssim_val = float(np.mean(ssim_scores))
    print("SSIM", ssim_val)

    bs = args.batch_size

    # ---- AlexNet ----
    from torchvision.models import alexnet, AlexNet_Weights

    alex_weights = AlexNet_Weights.IMAGENET1K_V1
    alex_model = create_feature_extractor(
        alexnet(weights=alex_weights), return_nodes=["features.4", "features.11"]
    ).to(device)
    alex_model.eval().requires_grad_(False)
    alex_pre = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    reals2 = _extract_feats(
        all_images, alex_model, alex_pre, device, bs, "features.4"
    )
    preds2 = _extract_feats(
        all_brain_recons, alex_model, alex_pre, device, bs, "features.4"
    )
    alexnet2 = two_way_from_feats(reals2, preds2)
    reals5 = _extract_feats(
        all_images, alex_model, alex_pre, device, bs, "features.11"
    )
    preds5 = _extract_feats(
        all_brain_recons, alex_model, alex_pre, device, bs, "features.11"
    )
    alexnet5 = two_way_from_feats(reals5, preds5)
    print("AlexNet(2)", alexnet2, "AlexNet(5)", alexnet5)
    del alex_model, reals2, preds2, reals5, preds5
    if use_cuda:
        torch.cuda.empty_cache()

    # ---- InceptionV3 ----
    from torchvision.models import inception_v3, Inception_V3_Weights

    inc_w = Inception_V3_Weights.DEFAULT
    inception_model = create_feature_extractor(
        inception_v3(weights=inc_w), return_nodes=["avgpool"]
    ).to(device)
    inception_model.eval().requires_grad_(False)
    inc_pre = transforms.Compose(
        [
            transforms.Resize(342, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    reals = _extract_feats(
        all_images, inception_model, inc_pre, device, bs, "avgpool"
    )
    preds = _extract_feats(
        all_brain_recons, inception_model, inc_pre, device, bs, "avgpool"
    )
    inception = two_way_from_feats(reals, preds)
    print("InceptionV3", inception)
    del inception_model, reals, preds
    if use_cuda:
        torch.cuda.empty_cache()

    # ---- CLIP ----
    try:
        import clip

        clip_model, _ = clip.load("ViT-L/14", device=device)
        clip_encode = clip_model.encode_image
    except Exception as e:
        print("WARNING: openai-clip ({}); using open_clip".format(e))
        import open_clip

        clip_model, _, _ = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=str(device)
        )
        clip_encode = clip_model.encode_image
    clip_pre = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ]
    )
    reals = _extract_feats(all_images, clip_encode, clip_pre, device, bs, None)
    preds = _extract_feats(all_brain_recons, clip_encode, clip_pre, device, bs, None)
    clip_score = two_way_from_feats(reals, preds)
    print("CLIP", clip_score)
    del clip_model, reals, preds
    if use_cuda:
        torch.cuda.empty_cache()

    # ---- EffNet-B (correlation distance; lower better) ----
    from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights

    eff_w = EfficientNet_B1_Weights.DEFAULT
    eff_model = create_feature_extractor(
        efficientnet_b1(weights=eff_w), return_nodes=["avgpool"]
    ).to(device)
    eff_model.eval().requires_grad_(False)
    eff_pre = transforms.Compose(
        [
            transforms.Resize(255, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    gt = _extract_feats(all_images, eff_model, eff_pre, device, bs, "avgpool")
    fake = _extract_feats(all_brain_recons, eff_model, eff_pre, device, bs, "avgpool")
    effnet = float(
        np.array([sp.spatial.distance.correlation(gt[i], fake[i]) for i in range(n)]).mean()
    )
    print("EffNet-B", effnet)
    del eff_model, gt, fake
    if use_cuda:
        torch.cuda.empty_cache()

    # ---- SwAV ----
    swav_model = torch.hub.load("facebookresearch/swav:main", "resnet50")
    swav_model = create_feature_extractor(swav_model, return_nodes=["avgpool"]).to(device)
    swav_model.eval().requires_grad_(False)
    swav_pre = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    gt = _extract_feats(all_images, swav_model, swav_pre, device, bs, "avgpool")
    fake = _extract_feats(all_brain_recons, swav_model, swav_pre, device, bs, "avgpool")
    swav = float(
        np.array([sp.spatial.distance.correlation(gt[i], fake[i]) for i in range(n)]).mean()
    )
    print("SwAV", swav)

    data = {
        "Metric": [
            "PixCorr",
            "SSIM",
            "AlexNet(2)",
            "AlexNet(5)",
            "InceptionV3",
            "CLIP",
            "EffNet-B",
            "SwAV",
        ],
        "Value": [
            pixcorr,
            ssim_val,
            alexnet2,
            alexnet5,
            inception,
            clip_score,
            effnet,
            swav,
        ],
    }
    df = pd.DataFrame(data)
    print(df.to_string(index=False))
    csv_path = os.path.join(out_dir, "metrics.csv")
    json_path = os.path.join(out_dir, "metrics.json")
    df.to_csv(csv_path, sep="\t", index=False)
    with open(json_path, "w") as f:
        json.dump(dict(zip(data["Metric"], data["Value"])), f, indent=2)
    print("saved", csv_path)
    print("saved", json_path)


if __name__ == "__main__":
    main()
