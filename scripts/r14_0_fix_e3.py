"""Re-run R14-0 E3 with true D2-fused RN50 targets (get_image_feature cache).

Writes under --out_dir (default: sibling of previous run): window_ablation_fused.csv
Does not overwrite other R14-0 plots; does not touch R13.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from r14_0_temporal_diagnosis import (  # noqa: E402
    build_eeg_model,
    embed_with_window_mask,
    load_subject_ckpt,
    retrieval_metrics,
)
from recon_cache_features import load_eeg_split  # noqa: E402
from recon_common import normalize_image_id  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_root", required=True)
    p.add_argument("--subject", type=int, default=1)
    p.add_argument(
        "--fused_pt",
        default=os.path.join(ROOT, "logs", "r14_cache", "image_fused_rn50.pt"),
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--batch_size", type=int, default=64)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    if not os.path.isfile(args.fused_pt):
        raise FileNotFoundError(
            "missing {}; run: python scripts/r14_cache_fused_rn50.py --ckpt_root ...".format(
                args.fused_pt
            )
        )
    fused = torch.load(args.fused_pt, weights_only=False, map_location="cpu")
    fused = {normalize_image_id(k): v.float() for k, v in fused.items()}

    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    eeg, keys = load_eeg_split(data_path, args.subject, "train")
    n = len(eeg)
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * 0.05))
    val_idx = perm[:n_val]
    eeg_va = eeg[val_idx]
    keys_va = [normalize_image_id(keys[i]) for i in val_idx]
    z_img = torch.stack([fused[k] for k in keys_va], 0).to(device)
    z_img = F.normalize(z_img, dim=-1)

    model = build_eeg_model(device)
    ckpt, _ = load_subject_ckpt(model, args.ckpt_root, args.subject, device)
    print("loaded", ckpt, "val", len(eeg_va))

    rows = []

    def run(name, mode, win_idx=None):
        zs = []
        for i in tqdm.tqdm(range(0, len(eeg_va), args.batch_size), desc=name):
            xb = eeg_va[i : i + args.batch_size].to(device)
            zs.append(embed_with_window_mask(model, xb, mode, win_idx))
        z = torch.cat(zs, 0)
        m = retrieval_metrics(z, z_img)
        row = {"setting": name, **m}
        rows.append(row)
        print(name, m)
        return row

    run("all_windows", "all")
    for w in range(6):
        run("keep_W{}".format(w + 1), "keep", w)
    for w in range(6):
        run("drop_W{}".format(w + 1), "drop", w)

    csv_path = os.path.join(args.out_dir, "window_ablation_fused.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "cos", "top1", "top5", "two_way"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    keep = [r for r in rows if r["setting"].startswith("keep_")]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar([r["setting"] for r in keep], [r["cos"] for r in keep], color="#3b6ea5")
    base = rows[0]["cos"]
    ax.axhline(base, color="crimson", ls="--", label="all={:.3f}".format(base))
    ax.set_ylabel("cos(EEG, fused RN50)")
    ax.set_title("E3 fixed: single-window keep (D2-fused target)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "window_ablation_fused_keep.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(args.out_dir, "e3_fused_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"ckpt": ckpt, "rows": rows}, f, indent=2)
    print("DONE", csv_path)


if __name__ == "__main__":
    main()
