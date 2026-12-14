#!/usr/bin/env python3
"""Analyze D2 LF/HF fusion weights for exps 9/10/12; save scatter PNGs + summary JSON."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "9_lam1.0": ROOT / "weights_d2_9",
    "10_lam0.1": ROOT / "weights_d2_10",
    "12_lam0.5": ROOT / "weights_d2_12",
}
OUT_DIR = ROOT / "weights_d2_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_run(dirpath: Path) -> dict:
    paths = sorted(dirpath.glob("*fusion_weights.pt"))
    if not paths:
        raise FileNotFoundError(dirpath)
    lf_all, hf_all, def_all, ent_all, rates_all, deltas = [], [], [], [], [], []
    view_keys = None
    for p in paths:
        d = torch.load(p, map_location="cpu")
        rates = d["rates_mean_over_dim"]
        N = int(d["n_views"])
        keys = list(d["blur_level"])
        view_keys = keys
        lf_idx = [i for i, k in enumerate(keys) if str(k).startswith("lf")]
        hf_idx = [i for i, k in enumerate(keys) if str(k).startswith("hf")]
        lf = rates[:, lf_idx].sum(1)
        hf = rates[:, hf_idx].sum(1) if hf_idx else torch.zeros(rates.shape[0])
        de = rates[:, N:].sum(1)
        p_safe = rates.clamp_min(1e-12)
        ent = -(p_safe * p_safe.log()).sum(1)
        lf_all.append(lf)
        hf_all.append(hf)
        def_all.append(de)
        ent_all.append(ent)
        rates_all.append(rates)
        if d.get("delta") is not None:
            deltas.append(d["delta"].squeeze(-1))
    lf = torch.cat(lf_all)
    hf = torch.cat(hf_all)
    de = torch.cat(def_all)
    ent = torch.cat(ent_all)
    rates = torch.cat(rates_all, 0)
    out = {
        "n_images": int(lf.numel()),
        "n_files": len(paths),
        "view_keys": view_keys,
        "lf_mean": float(lf.mean()),
        "lf_std": float(lf.std()),
        "hf_mean": float(hf.mean()),
        "hf_std": float(hf.std()),
        "def_mean": float(de.mean()),
        "def_std": float(de.std()),
        "ent_mean": float(ent.mean()),
        "ent_std": float(ent.std()),
        "ent_uniform": math.log(rates.shape[1]),
        "rate_std_across_img_mean": float(rates.std(0).mean()),
        "rate_var_across_img_mean": float(rates.var(0).mean()),
        "lf_hf_corr": float(torch.corrcoef(torch.stack([lf, hf]))[0, 1]),
        "lf": lf,
        "hf": hf,
        "ent": ent,
        "rates": rates,
    }
    if deltas:
        delta = torch.cat(deltas, 0)
        out["delta_mean_abs"] = float(delta.abs().mean())
        out["delta_max_abs"] = float(delta.abs().max())
        out["delta_across_img_std_mean"] = float(delta.std(0).mean())
        out["delta_signed_mean"] = delta.mean(0).tolist()
        out["delta_abs_per_view"] = delta.abs().mean(0).tolist()
        vm = delta.mean(0, keepdim=True)
        cos = (delta * vm).sum() / (delta.norm() * vm.expand_as(delta).norm() + 1e-8)
        out["delta_cosine_to_global"] = float(cos)
        # LF vs HF delta mass (signed mean on lf/hf indices)
        lf_idx = [i for i, k in enumerate(view_keys) if str(k).startswith("lf")]
        hf_idx = [i for i, k in enumerate(view_keys) if str(k).startswith("hf")]
        out["delta_lf_signed_mean"] = float(delta[:, lf_idx].mean())
        out["delta_hf_signed_mean"] = float(delta[:, hf_idx].mean()) if hf_idx else None
    return out


def main():
    loaded = {}
    summary = {}
    for name, path in RUNS.items():
        r = load_run(path)
        loaded[name] = r
        summary[name] = {k: v for k, v in r.items() if k not in ("lf", "hf", "ent", "rates")}
        print("====", name, "====")
        for k, v in summary[name].items():
            print(f"  {k}: {v}")

    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Scatter: LF vs HF
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    colors = {"9_lam1.0": "#1f77b4", "10_lam0.1": "#2ca02c", "12_lam0.5": "#ff7f0e"}
    titles = {"9_lam1.0": "⑨ λ=1.0", "10_lam0.1": "⑩ λ=0.1", "12_lam0.5": "⑫ λ=0.5"}
    for ax, name in zip(axes, RUNS.keys()):
        r = loaded[name]
        ax.scatter(r["lf"].numpy(), r["hf"].numpy(), s=8, alpha=0.35, c=colors[name], linewidths=0)
        ax.axline((0.5, 0.5), slope=-1, color="#888", lw=0.8, ls="--", label="LF+HF=1 (no default)")
        ax.set_xlabel("LF weight sum")
        ax.set_ylabel("HF weight sum")
        ax.set_title(
            f"{titles[name]}\n"
            f"LF={r['lf_mean']:.3f}±{r['lf_std']:.3f}  HF={r['hf_mean']:.3f}±{r['hf_std']:.3f}\n"
            f"corr={r['lf_hf_corr']:.2f}  |Δ|={r.get('delta_mean_abs', float('nan')):.3f}"
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.55)
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("D2 test-image LF vs HF fusion mass (mean over feature dims)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "scatter_lf_hf.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Overlay scatter
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name in RUNS.keys():
        r = loaded[name]
        ax.scatter(
            r["lf"].numpy(),
            r["hf"].numpy(),
            s=10,
            alpha=0.25,
            c=colors[name],
            label=titles[name],
            linewidths=0,
        )
    ax.set_xlabel("LF weight sum")
    ax.set_ylabel("HF weight sum")
    ax.set_title("⑨ / ⑩ / ⑫ overlay")
    ax.set_xlim(0.2, 0.95)
    ax.set_ylim(0.0, 0.5)
    ax.legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "scatter_lf_hf_overlay.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Per-view mean rates bar for exp9
    r9 = loaded["9_lam1.0"]
    mean_rates = r9["rates"].mean(0).numpy()
    keys = list(r9["view_keys"]) + [f"def{i}" for i in range(len(mean_rates) - len(r9["view_keys"]))]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(range(len(mean_rates)), mean_rates, color=["#4c78a8"] * 6 + ["#f58518"] * 6 + ["#54a24b"] * 4)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=45, ha="right")
    ax.set_ylabel("mean Softmax weight")
    ax.set_title("⑨ mean fusion weight per view (test, all subjects)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bar_mean_rates_exp9.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("Wrote:", OUT_DIR)


if __name__ == "__main__":
    main()
