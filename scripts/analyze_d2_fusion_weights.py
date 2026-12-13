#!/usr/bin/env python3
"""Analyze D2 fusion_weights.pt dumps (⑧ / ⑨).

Usage (on server):
  python scripts/analyze_d2_fusion_weights.py \
    --run_dir logs/main_eeg.py/rgb_gauss_lf12_dyn_ctx/2026-12-12-11-14
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import torch


def summarize_one(path: str) -> dict:
    d = torch.load(path, map_location="cpu")
    rates = d["rates_mean_over_dim"]  # T x (N+4)
    N = int(d["n_views"])
    n_def = int(d["n_default"])
    view_keys = list(d.get("blur_level") or [f"v{i}" for i in range(N)])

    out = {
        "path": path,
        "T": rates.shape[0],
        "N": N,
        "n_default": n_def,
        "view_keys": view_keys,
        "rates_mean": rates.mean(0),          # N+4
        "rates_std": rates.std(0),            # across images
        "rates_var": d.get("rates_var_across_images"),
        "weight_sum_lf_mean": None,
        "weight_sum_hf_mean": None,
        "weight_sum_default_mean": float(rates[:, N:].sum(1).mean()),
        "delta_mean_abs": None,
        "delta_std": None,
        "delta_mean": None,
        "delta_max_abs": None,
    }
    if d.get("weight_sum_lf") is not None:
        out["weight_sum_lf_mean"] = float(d["weight_sum_lf"].mean())
    if d.get("weight_sum_hf") is not None:
        out["weight_sum_hf_mean"] = float(d["weight_sum_hf"].mean())

    if d.get("delta") is not None:
        delta = d["delta"].squeeze(-1)  # T x N
        out["delta_mean_abs"] = delta.abs().mean(0)
        out["delta_std"] = delta.std(0)
        out["delta_mean"] = delta.mean(0)
        out["delta_max_abs"] = float(delta.abs().max())
        # how sample-specific? mean pairwise std already in delta_std
        out["delta_across_img_std_mean"] = float(delta.std(0).mean())
        out["delta_global_mean_abs"] = float(delta.abs().mean())
    return out


def print_report(items: list) -> None:
    print("=" * 72)
    print("D2 fusion weight analysis (val-selected checkpoint, test images)")
    print("=" * 72)

    # aggregate across subjects
    rates_stack = []
    delta_abs_stack = []
    delta_stack = []
    def_sums = []
    lf_sums = []
    hf_sums = []
    max_abs = []

    for it in items:
        print(f"\n--- {os.path.basename(it['path'])}  T={it['T']} ---")
        if it["delta_global_mean_abs"] is not None:
            print(
                f"  delta: global_mean_abs={it['delta_global_mean_abs']:.4f}  "
                f"across_img_std_mean={it['delta_across_img_std_mean']:.4f}  "
                f"max_abs={it['delta_max_abs']:.4f}"
            )
        print(
            f"  weight_sum_default_mean={it['weight_sum_default_mean']:.4f}  "
            f"lf_mean={it['weight_sum_lf_mean']}  hf_mean={it['weight_sum_hf_mean']}"
        )
        rates_stack.append(it["rates_mean"])
        def_sums.append(it["weight_sum_default_mean"])
        if it["weight_sum_lf_mean"] is not None:
            lf_sums.append(it["weight_sum_lf_mean"])
        if it["weight_sum_hf_mean"] is not None:
            hf_sums.append(it["weight_sum_hf_mean"])
        if it["delta_mean_abs"] is not None:
            delta_abs_stack.append(it["delta_mean_abs"])
            delta_stack.append(it["delta_mean"])
            max_abs.append(it["delta_max_abs"])

    rates_mean = torch.stack(rates_stack, 0).mean(0)
    rates_std_sub = torch.stack(rates_stack, 0).std(0)
    N = items[0]["N"]
    keys = items[0]["view_keys"] + [f"default_{i}" for i in range(items[0]["n_default"])]

    print("\n" + "=" * 72)
    print("AGGREGATE over subjects (mean of per-subject mean rates)")
    print("=" * 72)
    print(f"{'view':<12} {'mean_rate':>10} {'std_across_sub':>14}")
    for k, m, s in zip(keys, rates_mean.tolist(), rates_std_sub.tolist()):
        print(f"{k:<12} {m:10.4f} {s:14.4f}")

    print(f"\nmean weight_sum_default = {sum(def_sums)/len(def_sums):.4f}")
    if lf_sums:
        print(f"mean weight_sum_lf      = {sum(lf_sums)/len(lf_sums):.4f}")
    if hf_sums:
        print(f"mean weight_sum_hf      = {sum(hf_sums)/len(hf_sums):.4f}")

    if delta_abs_stack:
        d_abs = torch.stack(delta_abs_stack, 0).mean(0)
        d_mean = torch.stack(delta_stack, 0).mean(0)
        print("\n" + "=" * 72)
        print("DELTA per view (avg over subjects of |delta| / signed mean)")
        print("=" * 72)
        print(f"{'view':<12} {'mean_abs':>10} {'signed_mean':>12}")
        for k, a, m in zip(keys[:N], d_abs.tolist(), d_mean.tolist()):
            print(f"{k:<12} {a:10.4f} {m:12.4f}")
        print(f"\nglobal mean |delta| ≈ {float(d_abs.mean()):.4f}")
        print(f"max |delta| over all dumps ≈ {max(max_abs):.4f}")

        # interpretation helpers
        print("\n" + "=" * 72)
        print("QUICK READ")
        print("=" * 72)
        g = float(d_abs.mean())
        mx = max(max_abs)
        # reload one file for across-image rate variance
        rates_var = items[0].get("rates_var")
        if rates_var is not None:
            print(f"example rates_var_across_images (sub1) mean={float(rates_var.mean()):.6f}  "
                  f"max={float(rates_var.max()):.6f}")
        if g < 0.05 and mx < 0.2:
            print("-> delta small: D2 barely moves logits (under-used or collapsed).")
        elif g > 0.3 or mx > 1.5:
            print("-> delta LARGE vs lambda=1.0: likely overwriting Static fusion.")
        else:
            print("-> delta moderate: check whether variance is sample-specific but harmful.")
        def_m = sum(def_sums) / len(def_sums)
        if def_m > 0.25:
            print(f"-> default features take {def_m:.1%} mass — may dilute freq views.")
        else:
            print(f"-> default mass {def_m:.1%} looks reasonable.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run_dir",
        type=str,
        default="logs/main_eeg.py/rgb_gauss_lf12_dyn_ctx/2026-12-12-11-14",
        help="Directory containing *_fusion_weights.pt",
    )
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run_dir = args.run_dir
    if not os.path.isabs(run_dir):
        run_dir = os.path.join(root, run_dir)

    paths = sorted(glob.glob(os.path.join(run_dir, "*_fusion_weights.pt")))
    if not paths:
        print(f"No *_fusion_weights.pt under {run_dir}", file=sys.stderr)
        sys.exit(1)

    items = [summarize_one(p) for p in paths]
    print(f"Loaded {len(items)} files from {run_dir}")
    print_report(items)


if __name__ == "__main__":
    main()
