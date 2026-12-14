#!/usr/bin/env python3
"""Analyses A/B/C for D2 exp9 (rgb_disk_lf6_hf6 dyn_ctx λ=1).

A: 200 unique test images — LF/HF ratio distribution
B: ||W_dyn - W_static||_1  (same checkpoint; static = Softmax(S), dyn from dump)
C: quintile groups by LF/(LF+HF) vs Top-1 (needs EEG+features under data_path)

Usage:
  python scripts/analyze_d2_abc.py --run_dir weights_d2_9
  python scripts/analyze_d2_abc.py --run_dir weights_d2_9 --data_path /workspace/jwy/data/things-eeg
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_fusion_by_subject(run_dir: Path):
    out = {}
    for p in sorted(run_dir.glob("*_fusion_weights.pt")):
        # Brain_Visual_Encoder_EEG_subject{k}_fusion_weights.pt
        name = p.name
        sub = int(name.split("subject")[1].split("_")[0])
        out[sub] = torch.load(p, map_location="cpu")
    return out


def static_rates_md(select_pth: Path, n_full: int = 16) -> torch.Tensor:
    sd = torch.load(select_pth, map_location="cpu")
    S = sd["learned_scale"][:, :n_full]  # 1, n_full, D
    W = torch.softmax(S, dim=-2)  # 1, n_full, D
    return W.mean(dim=-1).squeeze(0)  # n_full


def analysis_ab(run_dir: Path, out_dir: Path):
    fusions = load_fusion_by_subject(run_dir)
    # --- A: unique 200 images (average rates across subjects) ---
    by_key = defaultdict(list)
    view_keys = None
    for sub, d in fusions.items():
        view_keys = list(d["blur_level"])
        rates = d["rates_mean_over_dim"]  # 200, 16
        for i, k in enumerate(d["keys"]):
            by_key[k].append(rates[i])
    assert len(by_key) == 200
    N = len(view_keys)
    lf_idx = list(range(6))
    hf_idx = list(range(6, 12))

    keys_sorted = sorted(by_key.keys())
    R = torch.stack([torch.stack(by_key[k], 0).mean(0) for k in keys_sorted], 0)  # 200,16
    lf = R[:, lf_idx].sum(1)
    hf = R[:, hf_idx].sum(1)
    de = R[:, N:].sum(1)
    ratio = lf / (lf + hf + 1e-12)

    a = {
        "n_unique_images": 200,
        "lf_mean": float(lf.mean()),
        "lf_std": float(lf.std()),
        "hf_mean": float(hf.mean()),
        "hf_std": float(hf.std()),
        "def_mean": float(de.mean()),
        "def_std": float(de.std()),
        "ratio_lf_over_lfhf_mean": float(ratio.mean()),
        "ratio_lf_over_lfhf_std": float(ratio.std()),
        "ratio_min": float(ratio.min()),
        "ratio_max": float(ratio.max()),
        "per_view_std_across_200_mean": float(R.std(0).mean()),
        "mean_rates_per_view": R.mean(0).tolist(),
        "view_keys": view_keys + [f"def_{i}" for i in range(4)],
    }

    # --- B: per subject, per image L1 vs Softmax(S) ---
    dw_all = []
    dw_by_sub = {}
    for sub, d in fusions.items():
        pth = run_dir / f"Brain_Visual_Encoder_EEG_subject{sub}_select.pth"
        W_s = static_rates_md(pth, n_full=d["rates_mean_over_dim"].shape[1])
        W_d = d["rates_mean_over_dim"]  # 200,16
        # L1 over 16 views
        dw = (W_d - W_s.unsqueeze(0)).abs().sum(1)  # 200
        dw_all.append(dw)
        dw_by_sub[sub] = {
            "Dw_mean": float(dw.mean()),
            "Dw_std": float(dw.std()),
            "Dw_min": float(dw.min()),
            "Dw_max": float(dw.max()),
            "static_lf": float(W_s[lf_idx].sum()),
            "static_hf": float(W_s[hf_idx].sum()),
            "static_def": float(W_s[N:].sum()),
            "dyn_lf_mean": float(W_d[:, lf_idx].sum(1).mean()),
            "dyn_hf_mean": float(W_d[:, hf_idx].sum(1).mean()),
            "dyn_def_mean": float(W_d[:, N:].sum(1).mean()),
        }
    dw_cat = torch.cat(dw_all, 0)
    b = {
        "Dw_definition": "mean_D Softmax(S+λΔ) vs mean_D Softmax(S); L1 over 16 views; same D2 select ckpt",
        "Dw_mean_all": float(dw_cat.mean()),
        "Dw_std_all": float(dw_cat.std()),
        "Dw_min_all": float(dw_cat.min()),
        "Dw_max_all": float(dw_cat.max()),
        "per_subject": dw_by_sub,
        "note": "W_static is inference ablation of Δ on the D2-trained S, not experiment-⑥ checkpoint",
    }

    # plots A
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(ratio.numpy(), bins=20, color="#4c78a8", edgecolor="white")
    axes[0].set_xlabel("LF / (LF+HF)")
    axes[0].set_ylabel("#images (200 unique)")
    axes[0].set_title(f"A: ratio mean={ratio.mean():.3f}±{ratio.std():.3f}")
    axes[1].scatter(lf.numpy(), hf.numpy(), s=18, alpha=0.65, c="#4c78a8", linewidths=0)
    axes[1].set_xlabel("LF sum")
    axes[1].set_ylabel("HF sum")
    axes[1].set_title("A: 200 unique images (subj-avg rates)")
    fig.tight_layout()
    fig.savefig(out_dir / "A_ratio_hist_scatter.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # plot B
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(dw_cat.numpy(), bins=30, color="#f58518", edgecolor="white")
    ax.axvline(float(dw_cat.mean()), color="#333", ls="--", label=f"mean={dw_cat.mean():.3f}")
    ax.set_xlabel(r"$D_W=\|W^{dyn}-W^{static}\|_1$")
    ax.set_ylabel("count (10×200)")
    ax.set_title("B: dynamic vs static fusion weights (mean over dims)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "B_Dw_hist.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # static vs dyn mean bar (avg over subjects of mean rates)
    W_s_stack = []
    W_d_mean = []
    for sub, d in fusions.items():
        pth = run_dir / f"Brain_Visual_Encoder_EEG_subject{sub}_select.pth"
        W_s_stack.append(static_rates_md(pth, n_full=16))
        W_d_mean.append(d["rates_mean_over_dim"].mean(0))
    Ws = torch.stack(W_s_stack, 0).mean(0)
    Wd = torch.stack(W_d_mean, 0).mean(0)
    labels = view_keys + [f"def{i}" for i in range(4)]
    x = np.arange(16)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(x - 0.2, Ws.numpy(), 0.4, label="static Softmax(S)", color="#9ecae1")
    ax.bar(x + 0.2, Wd.numpy(), 0.4, label="dynamic (dump)", color="#e6550d")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("mean weight")
    ax.set_title("B: static vs dynamic mean fusion weights (avg subjects)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "B_static_vs_dyn_bars.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return a, b, keys_sorted, R, ratio, fusions


def _load_test_batch(data_path: Path, sub: int, select_chs, blur_level, feature_tag):
    """Load one subject's test EEG + multi-view image features (no main_eeg import)."""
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
    if not feat_path.exists():
        raise FileNotFoundError(feat_path)
    if not eeg_path.exists():
        raise FileNotFoundError(eeg_path)

    test_feat = torch.load(str(feat_path), map_location="cpu", weights_only=False)
    loaded = torch.load(str(eeg_path), map_location="cpu", weights_only=False)
    eeg_raw = loaded["eeg"]
    if not torch.is_tensor(eeg_raw):
        eeg_raw = torch.from_numpy(eeg_raw)
    # same as main_eeg.get_dataset: (N, trials, ch, time) -> mean trials -> (N, ch, time)
    eeg = eeg_raw[:, :, selected_idx].mean(axis=1)[:, :, 0:250].float()
    index_dict = loaded["img"][:, 0]
    keys = [str(k).replace("\\", "/") for k in index_dict]

    img_list = []
    for k in keys:
        views = [test_feat[v][k].float() for v in blur_level]
        img_list.append(torch.stack(views, 0))
    img_list = torch.stack(img_list, 0)  # T, 12, D
    return eeg, img_list, keys


def analysis_c(run_dir: Path, out_dir: Path, data_path: Path, keys_sorted, ratio_unique, fusions):
    """Per-image Top-1 grouped by LF/(LF+HF) quintiles; post-hoc on test only."""
    sys.path.insert(0, str(ROOT))
    import models  # noqa: WPS433

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    blur_level = cfg["blur_level"]
    feature_tag = cfg["feature_tag"]
    select_chs = cfg["select_chs"]
    feat_path = data_path / "Image_feature" / f"{feature_tag}_test.pt"
    if not feat_path.exists():
        return {"skipped": True, "reason": f"missing {feat_path}"}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    q = torch.quantile(ratio_unique, torch.linspace(0, 1, 6))
    bins = torch.bucketize(ratio_unique, q[1:-1])  # 200
    key_to_bin = {keys_sorted[i]: int(bins[i]) for i in range(len(keys_sorted))}

    per_sub = {}
    hit_by_bin = defaultdict(list)

    for sub, _d in sorted(fusions.items()):
        eeg, img_list, batch_keys = _load_test_batch(
            data_path, sub, select_chs, blur_level, feature_tag
        )
        eeg = eeg.to(device)
        img_list = img_list.to(device)

        model = models.Brain_Visual_Encoder_EEG(
            len(select_chs), 1024, 250, fusion_mode="dyn_ctx", lambda_dyn=1.0
        ).to(device)
        sd = torch.load(
            run_dir / f"Brain_Visual_Encoder_EEG_subject{sub}_select.pth",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(sd)
        model.eval()
        with torch.no_grad():
            tfea = model(eeg)
            tfea = tfea / tfea.norm(dim=-1, keepdim=True)
            embed = model.get_image_feature(img_list)
            embed = embed / embed.norm(dim=-1, keepdim=True)
            sim = tfea @ embed.transpose(-1, -2)
            pred = sim.argmax(dim=-1).cpu()
            label = torch.arange(eeg.shape[0])
            hit = (pred == label).float()

        for i, k in enumerate(batch_keys):
            k2 = k.replace("\\", "/")
            if k2 not in key_to_bin:
                # try match without prefix differences
                raise KeyError(f"subject {sub}: key not in ratio map: {k2}")
            b = key_to_bin[k2]
            hit_by_bin[b].append(float(hit[i]))
        per_sub[sub] = float(hit.mean())
        print(f"  C subject {sub}: top1={per_sub[sub]:.3f}")

    c = {
        "skipped": False,
        "quintile_edges_ratio": q.tolist(),
        "top1_by_ratio_quintile": {
            str(i): {
                "n": len(hit_by_bin[i]),
                "top1": float(np.mean(hit_by_bin[i])) if hit_by_bin[i] else None,
            }
            for i in range(5)
        },
        "overall_top1_mean_subjects": float(np.mean(list(per_sub.values()))),
        "per_subject_top1": per_sub,
        "note": "Post-hoc test-set analysis only; do not tune on this.",
    }

    xs = list(range(5))
    ys = [c["top1_by_ratio_quintile"][str(i)]["top1"] or 0 for i in xs]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(xs, ys, color="#54a24b", edgecolor="white")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Q{i+1}" for i in xs])
    ax.set_ylabel("Top-1")
    ax.set_xlabel("LF/(LF+HF) quintile (low->high LF share)")
    ax.set_title("C: retrieval Top-1 by LF/HF ratio group")
    ax.set_ylim(0, 1)
    for i, y in enumerate(ys):
        ax.text(i, y + 0.02, f"{y:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "C_top1_by_ratio_quintile.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return c


def analysis_c_proxy_without_eeg(out_dir: Path, ratio: torch.Tensor, R: torch.Tensor, a: dict):
    """If no EEG data: still report weight-side grouping stats (not Top-1)."""
    q = torch.quantile(ratio, torch.linspace(0, 1, 6))
    bins = torch.bucketize(ratio, q[1:-1])
    rows = []
    for i in range(5):
        m = bins == i
        rows.append(
            {
                "quintile": i + 1,
                "n": int(m.sum()),
                "ratio_mean": float(ratio[m].mean()),
                "lf_mean": float(R[m, :6].sum(1).mean()),
                "hf_mean": float(R[m, 6:12].sum(1).mean()),
                "def_mean": float(R[m, 12:].sum(1).mean()),
            }
        )
    c = {
        "skipped": True,
        "reason": "no local EEG/image feature path; weight-only quintile stats below",
        "weight_only_quintiles": rows,
        "quintile_edges_ratio": q.tolist(),
        "how_to_run_full_C": (
            "On server: python scripts/analyze_d2_abc.py "
            "--run_dir weights_d2_9 --data_path /workspace/jwy/data/things-eeg"
        ),
    }
    fig, ax = plt.subplots(figsize=(6, 3.6))
    xs = [r["quintile"] for r in rows]
    ax.plot(xs, [r["lf_mean"] for r in rows], "-o", label="LF")
    ax.plot(xs, [r["hf_mean"] for r in rows], "-o", label="HF")
    ax.plot(xs, [r["def_mean"] for r in rows], "-o", label="default")
    ax.set_xlabel("LF/(LF+HF) quintile")
    ax.set_ylabel("weight sum")
    ax.set_title("C proxy: weight composition by ratio quintile (no Top-1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "C_proxy_weights_by_quintile.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, default="weights_d2_9")
    ap.add_argument("--data_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="weights_d2_analysis/abc")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    a, b, keys_sorted, R, ratio, fusions = analysis_ab(run_dir, out_dir)

    data_path = Path(args.data_path) if args.data_path else None
    if data_path is None:
        # try config
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        cand = Path(cfg.get("data_path", ""))
        data_path = cand if cand.exists() else None

    if data_path is not None and data_path.exists():
        try:
            c = analysis_c(run_dir, out_dir, data_path, keys_sorted, ratio, fusions)
        except Exception as e:
            c = analysis_c_proxy_without_eeg(out_dir, ratio, R, a)
            c["error_full_C"] = repr(e)
    else:
        c = analysis_c_proxy_without_eeg(out_dir, ratio, R, a)

    summary = {"A": a, "B": b, "C": c}
    with open(out_dir / "abc_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("==== A ====")
    for k, v in a.items():
        if k not in ("mean_rates_per_view", "view_keys"):
            print(f"  {k}: {v}")
    print("==== B ====")
    for k, v in b.items():
        if k != "per_subject":
            print(f"  {k}: {v}")
    print("  per_subject Dw_mean:", {s: b["per_subject"][s]["Dw_mean"] for s in b["per_subject"]})
    print("==== C ====")
    print(json.dumps(c, indent=2)[:2000])
    print("Wrote", out_dir)


if __name__ == "__main__":
    main()
