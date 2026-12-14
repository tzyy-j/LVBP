#!/usr/bin/env python3
"""Inference-only ablation for D2 exp9: is sample-level dynamics necessary?

Modes (per subject, frozen select checkpoint):
  A: Softmax(S + λ Δ_i)          normal dynamic
  B: Softmax(S + λ mean_Δ)       global mean residual (train images)
  C: Softmax(S + λ Δ_π(i))       shuffle residuals across test images (K repeats)
  D: Softmax(S)                  close dynamic branch

No retrain, no RN50 re-extract. Post-hoc test evaluation only.

Usage:
  python scripts/analyze_d2_inference_ablation.py \\
    --run_dir logs/main_eeg.py/rgb_disk_lf6_hf6_dyn_ctx/2026-12-12-12-42 \\
    --data_path /workspace/jwy/data/things-eeg \\
    --out_dir weights_d2_analysis/inference_ablation \\
    --shuffle_repeats 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_test_batch(data_path: Path, sub: int, select_chs, blur_level, feature_tag):
    channels = [
        "Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3",
        "F1", "F2", "F4", "F6", "F8", "FT9", "FT7", "FC5", "FC3", "FC1",
        "FCz", "FC2", "FC4", "FC6", "FT8", "FT10", "T7", "C5", "C3", "C1",
        "Cz", "C2", "C4", "C6", "T8", "TP9", "TP7", "CP5", "CP3", "CP1",
        "CPz", "CP2", "CP4", "CP6", "TP8", "TP10", "P7", "P5", "P3", "P1",
        "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8",
        "O1", "Oz", "O2",
    ]
    selected_idx = [channels.index(ch) for ch in select_chs]
    feat_path = data_path / "Image_feature" / f"{feature_tag}_test.pt"
    eeg_path = data_path / "preprocess_data" / f"sub-{sub:02d}" / "test.pt"
    test_feat = torch.load(str(feat_path), map_location="cpu", weights_only=False)
    loaded = torch.load(str(eeg_path), map_location="cpu", weights_only=False)
    eeg_raw = loaded["eeg"]
    if not torch.is_tensor(eeg_raw):
        eeg_raw = torch.from_numpy(eeg_raw)
    eeg = eeg_raw[:, :, selected_idx].mean(axis=1)[:, :, 0:250].float()
    keys = [str(k).replace("\\", "/") for k in loaded["img"][:, 0]]
    imgs = torch.stack(
        [torch.stack([test_feat[v][k].float() for v in blur_level], 0) for k in keys], 0
    )
    return eeg, imgs, keys


def load_train_image_bank(data_path: Path, blur_level, feature_tag, max_images: int = 0):
    """Unique training image multi-view features for mean_Δ."""
    feat_path = data_path / "Image_feature" / f"{feature_tag}_train.pt"
    train_feat = torch.load(str(feat_path), map_location="cpu", weights_only=False)
    keys = sorted(train_feat[blur_level[0]].keys())
    if max_images and len(keys) > max_images:
        rng = np.random.default_rng(0)
        keys = list(rng.choice(keys, size=max_images, replace=False))
    imgs = torch.stack(
        [torch.stack([train_feat[v][k].float() for v in blur_level], 0) for k in keys], 0
    )
    return imgs, keys


def fuse_and_embed(model, imgs, mode: str, mean_delta=None, delta_override=None):
    """Return L2-normalized image embeddings under fusion mode A/B/C/D."""
    B, N, D = imgs.shape
    imgs_full = torch.cat([imgs, model.default_feature.expand(B, -1, -1)], 1)
    n_full = imgs_full.shape[1]
    S = model.learned_scale[:, :n_full]

    if mode == "D":
        logits = S
    else:
        if mode == "A":
            delta = model._dynamic_delta(imgs)  # B,N,1
        elif mode == "B":
            assert mean_delta is not None
            delta = mean_delta.expand(B, -1, -1)
        elif mode == "C":
            assert delta_override is not None
            delta = delta_override
        else:
            raise ValueError(mode)
        delta_full = F.pad(delta, (0, 0, 0, model.n_default))
        logits = S + model.lambda_dyn * delta_full

    rates = torch.softmax(logits, dim=-2)
    img = torch.sum(imgs_full * rates, 1)
    img = model.img_adapter(img)
    img = img / img.norm(dim=-1, keepdim=True)
    return img


@torch.no_grad()
def top1_acc(eeg_f, img_f):
    eeg_f = eeg_f / eeg_f.norm(dim=-1, keepdim=True)
    sim = eeg_f @ img_f.transpose(-1, -2)
    pred = sim.argmax(dim=-1)
    label = torch.arange(eeg_f.shape[0], device=eeg_f.device)
    return float((pred == label).float().mean().cpu())


def eval_subject(model, eeg, imgs, mean_delta, shuffle_repeats: int, device: str):
    eeg = eeg.to(device)
    imgs = imgs.to(device)
    model.eval()
    eeg_f = model(eeg)

    out = {}
    out["A"] = top1_acc(eeg_f, fuse_and_embed(model, imgs, "A"))
    out["B"] = top1_acc(eeg_f, fuse_and_embed(model, imgs, "B", mean_delta=mean_delta.to(device)))
    out["D"] = top1_acc(eeg_f, fuse_and_embed(model, imgs, "D"))

    # C: shuffle deltas across the batch
    delta = model._dynamic_delta(imgs).detach()  # B,N,1
    c_scores = []
    for r in range(shuffle_repeats):
        perm = torch.randperm(imgs.shape[0], device=device)
        delta_shuf = delta[perm]
        c_scores.append(
            top1_acc(eeg_f, fuse_and_embed(model, imgs, "C", delta_override=delta_shuf))
        )
    out["C_mean"] = float(np.mean(c_scores))
    out["C_std"] = float(np.std(c_scores))
    out["C_all"] = c_scores
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--data_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="weights_d2_analysis/inference_ablation")
    ap.add_argument("--shuffle_repeats", type=int, default=10)
    ap.add_argument("--max_train_images", type=int, default=0, help="0=all unique train images")
    args = ap.parse_args()

    import models

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    blur_level = cfg["blur_level"]
    feature_tag = cfg["feature_tag"]
    select_chs = cfg["select_chs"]
    lambda_dyn = float(cfg.get("lambda_dyn", 1.0))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading train image bank for mean_Δ ...")
    train_imgs, train_keys = load_train_image_bank(
        data_path, blur_level, feature_tag, max_images=args.max_train_images
    )
    print(f"  train unique images for mean_Δ: {len(train_keys)}")

    per_sub = {}
    for sub in range(1, 11):
        print(f"==== subject {sub} ====")
        model = models.Brain_Visual_Encoder_EEG(
            len(select_chs), 1024, 250, fusion_mode="dyn_ctx", lambda_dyn=lambda_dyn
        ).to(device)
        sd = torch.load(
            run_dir / f"Brain_Visual_Encoder_EEG_subject{sub}_select.pth",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(sd)
        model.eval()

        # mean_Δ on train images (chunked)
        deltas = []
        bs = 256
        with torch.no_grad():
            for i in range(0, train_imgs.shape[0], bs):
                chunk = train_imgs[i : i + bs].to(device)
                deltas.append(model._dynamic_delta(chunk).cpu())
        mean_delta = torch.cat(deltas, 0).mean(dim=0, keepdim=True)  # 1,N,1

        eeg, imgs, _ = load_test_batch(data_path, sub, select_chs, blur_level, feature_tag)
        scores = eval_subject(
            model, eeg, imgs, mean_delta, args.shuffle_repeats, device
        )
        per_sub[sub] = scores
        print(
            f"  A={scores['A']:.3f}  B={scores['B']:.3f}  "
            f"C={scores['C_mean']:.3f}±{scores['C_std']:.3f}  D={scores['D']:.3f}"
        )

    # aggregate
    def mean_std(key):
        xs = [per_sub[s][key] for s in per_sub]
        return float(np.mean(xs)), float(np.std(xs))

    summary = {
        "modes": {
            "A": "Softmax(S+λΔ_i) normal dynamic",
            "B": "Softmax(S+λ mean_Δ) train-set mean residual",
            "C": f"Softmax(S+λΔ_π(i)) shuffle x{args.shuffle_repeats}",
            "D": "Softmax(S) dynamic off",
        },
        "lambda_dyn": lambda_dyn,
        "n_train_images_for_mean_delta": len(train_keys),
        "per_subject": per_sub,
        "avg": {
            "A": mean_std("A"),
            "B": mean_std("B"),
            "C_mean": mean_std("C_mean"),
            "D": mean_std("D"),
        },
        "interpretation_hint": {
            "A>>B_and_C": "sample-level dynamics help",
            "A≈B>D": "gain mostly from global frequency preference",
            "A>C": "image-weight pairing matters",
            "A≈B≈C≈D": "dynamic residual little effect at inference",
        },
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # bar plot
    labels = ["A dyn", "B meanΔ", "C shuffle", "D static"]
    means = [
        summary["avg"]["A"][0],
        summary["avg"]["B"][0],
        summary["avg"]["C_mean"][0],
        summary["avg"]["D"][0],
    ]
    stds = [
        summary["avg"]["A"][1],
        summary["avg"]["B"][1],
        summary["avg"]["C_mean"][1],
        summary["avg"]["D"][1],
    ]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(range(4), means, yerr=stds, color=["#4c78a8", "#f58518", "#e45756", "#9e9ac8"],
           edgecolor="white", capsize=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Top-1 (val-select ckpt, test)")
    ax.set_title("D2 inference ablation (mean±std over 10 subjects)")
    ax.set_ylim(min(means) - 0.05, max(means) + 0.05)
    for i, m in enumerate(means):
        ax.text(i, m + 0.008, f"{m:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "inference_ablation_top1.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("==== AVG ====")
    for k in ["A", "B", "C_mean", "D"]:
        m, s = summary["avg"][k]
        print(f"  {k}: {m:.4f} ± {s:.4f}")
    print("Wrote", out_dir)


if __name__ == "__main__":
    main()
