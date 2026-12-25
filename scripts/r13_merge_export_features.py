"""Merge R13.1 EEG exports from split ckpt dirs (e.g. Sub1–2 + Sub3–10) into one cache.

Writes logs/r13_cache/features/{eeg_train,eeg_test,image_clip_vit_h,meta}.

Usage:
  python scripts/r13_merge_export_features.py \\
    --ckpt_a logs/main_eeg.py/r13_clip_nL2_t0p07_eeg_win6_uneq_conv_k10_s21/2026-12-24-12-51 \\
    --subjects_a 1-2 \\
    --ckpt_b logs/main_eeg.py/r13_clip_nL2_t0p07_eeg_win6_uneq_conv_k10_s21/2026-12-25-02-08 \\
    --subjects_b 3-10
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from r13_export_eeg_features import build_r13_model  # noqa: E402
from recon_cache_features import (  # noqa: E402
    extract_eeg_for_subject,
    latest_run_dir,
    load_eeg_split,
)
from models.Encoder import EEG_TEMPORAL_WINDOWS  # noqa: E402


def parse_subjects(s: str):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def export_from(ckpt_root, subjects, device, batch_size, data_path):
    run_dir = latest_run_dir(ckpt_root)
    model = build_r13_model(device)
    eeg_train, eeg_test = {}, {}
    for sub in subjects:
        ckpt = os.path.join(
            run_dir, "Brain_Visual_Encoder_EEG_subject{}_select.pth".format(sub)
        )
        if not os.path.isfile(ckpt):
            hits = glob.glob(os.path.join(run_dir, "*subject{}_select.pth".format(sub)))
            if not hits:
                raise FileNotFoundError(ckpt)
            ckpt = hits[0]
        print("load", ckpt)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state, strict=True)
        tr_eeg, tr_keys = load_eeg_split(data_path, sub, "train")
        te_eeg, te_keys = load_eeg_split(data_path, sub, "test")
        eeg_train[sub] = extract_eeg_for_subject(
            model, tr_eeg, tr_keys, device, batch_size, subject=sub
        )
        eeg_train[sub]["ckpt"] = ckpt
        eeg_test[sub] = extract_eeg_for_subject(
            model, te_eeg, te_keys, device, batch_size, subject=sub
        )
        eeg_test[sub]["ckpt"] = ckpt
        print(
            "  sub{:02d} train {} test {} f_e {}".format(
                sub,
                tuple(eeg_train[sub]["z_e"].shape),
                tuple(eeg_test[sub]["z_e"].shape),
                tuple(eeg_train[sub]["f_e"].shape),
            )
        )
    return eeg_train, eeg_test, run_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_a", required=True)
    p.add_argument("--subjects_a", default="1-2")
    p.add_argument("--ckpt_b", required=True)
    p.add_argument("--subjects_b", default="3-10")
    p.add_argument(
        "--out_dir",
        default=os.path.join(ROOT, "logs", "r13_cache", "features"),
    )
    p.add_argument(
        "--clip_pt",
        default=os.path.join(ROOT, "logs", "recon_cache", "features", "image_clip_vit_h.pt"),
    )
    p.add_argument("--batch_size", type=int, default=64)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    os.makedirs(args.out_dir, exist_ok=True)

    tr_a, te_a, run_a = export_from(
        args.ckpt_a, parse_subjects(args.subjects_a), device, args.batch_size, data_path
    )
    tr_b, te_b, run_b = export_from(
        args.ckpt_b, parse_subjects(args.subjects_b), device, args.batch_size, data_path
    )

    eeg_train = {**tr_a, **tr_b}
    eeg_test = {**te_a, **te_b}
    overlap = set(tr_a) & set(tr_b)
    if overlap:
        raise RuntimeError("subject overlap between A and B: {}".format(sorted(overlap)))

    torch.save(eeg_train, os.path.join(args.out_dir, "eeg_train.pt"))
    torch.save(eeg_test, os.path.join(args.out_dir, "eeg_test.pt"))
    print("saved eeg_train/test n_subjects=", len(eeg_train))

    clip_dst = os.path.join(args.out_dir, "image_clip_vit_h.pt")
    if os.path.isfile(args.clip_pt):
        if os.path.islink(clip_dst) or os.path.isfile(clip_dst):
            os.remove(clip_dst)
        try:
            os.symlink(os.path.abspath(args.clip_pt), clip_dst)
        except OSError:
            shutil.copy2(args.clip_pt, clip_dst)
        # also link raw if present (MSE target)
        raw_src = os.path.join(os.path.dirname(args.clip_pt), "image_clip_vit_h_raw.pt")
        raw_dst = os.path.join(args.out_dir, "image_clip_vit_h_raw.pt")
        if os.path.isfile(raw_src) and not os.path.isfile(raw_dst):
            try:
                os.symlink(os.path.abspath(raw_src), raw_dst)
            except OSError:
                shutil.copy2(raw_src, raw_dst)
        norms_src = os.path.join(
            os.path.dirname(args.clip_pt), "image_clip_vit_h_raw_norms.pt"
        )
        norms_dst = os.path.join(args.out_dir, "image_clip_vit_h_raw_norms.pt")
        if os.path.isfile(norms_src) and not os.path.isfile(norms_dst):
            try:
                os.symlink(os.path.abspath(norms_src), norms_dst)
            except OSError:
                shutil.copy2(norms_src, norms_dst)

    meta = {
        "series": "R13",
        "stage": "R13.1_merged_export",
        "run_a": run_a,
        "run_b": run_b,
        "subjects_a": parse_subjects(args.subjects_a),
        "subjects_b": parse_subjects(args.subjects_b),
        "subjects": sorted(eeg_train.keys()),
        "eeg_temporal": "win6_uneq_conv",
        "image_supervise": "clip",
        "windows": [list(w) for w in EEG_TEMPORAL_WINDOWS["win6_unequal_overlap"]],
        "clip_pt": args.clip_pt,
        "note": "Z_E L2-normalized CLIP-aligned; F_E raw (B,6,25,10)",
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("DONE ->", args.out_dir)


if __name__ == "__main__":
    main()
