"""R13.1 → R13.2+: export Z_E (global) + F_E (6 windows) from CLIP-aligned EEG ckpts.

Writes under --out_dir (default logs/r13_cache/features):
  eeg_train.pt / eeg_test.pt:
    {sub: {'z_e': N×1024, 'f_e': N×6×25×10, 'keys': list[str], 'ckpt': str}}
  Copies / links image_clip_vit_h.pt reference in meta.

Usage:
  python scripts/r13_export_eeg_features.py \\
    --ckpt_root logs/main_eeg.py/r13_clip_eeg_win6_uneq_conv_k10_s21/<timestamp>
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

from recon_cache_features import (  # noqa: E402
    extract_eeg_for_subject,
    latest_run_dir,
    load_eeg_split,
)
import models  # noqa: E402
from models.Encoder import EEG_TEMPORAL_WINDOWS  # noqa: E402

SELECT_CHS = [
    "Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3",
    "F1", "F2", "F4", "F6", "F8", "FT9", "FT7", "FC5", "FC3", "FC1",
    "FCz", "FC2", "FC4", "FC6", "FT8", "FT10", "T7", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "T8", "TP9", "TP7", "CP5", "CP3", "CP1",
    "CPz", "CP2", "CP4", "CP6", "TP8", "TP10", "P7", "P5", "P3", "P1",
    "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "Oz", "O2",
]


def build_r13_model(device):
    """Match R13.1: same EEG temporal path; image fusion unused (static)."""
    return models.Brain_Visual_Encoder_EEG(
        len(SELECT_CHS),
        1024,
        250,
        fusion_mode="static",
        lambda_dyn=1.0,
        eeg_temporal="win6_uneq_conv",
        eeg_pool_len=10,
    ).to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ckpt_root",
        required=True,
        help="R13.1 main_eeg log folder with *_subject*_select.pth",
    )
    p.add_argument(
        "--out_dir",
        default=os.path.join(ROOT, "logs", "r13_cache", "features"),
    )
    p.add_argument(
        "--clip_pt",
        default=os.path.join(ROOT, "logs", "recon_cache", "features", "image_clip_vit_h.pt"),
    )
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--subjects", type=str, default="1-10")
    args = p.parse_args()

    def parse_subjects(s):
        out = []
        for part in str(s).split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
        return out

    subjects = parse_subjects(args.subjects)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    os.makedirs(args.out_dir, exist_ok=True)

    run_dir = latest_run_dir(args.ckpt_root)
    print("ckpt run_dir:", run_dir)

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
        incompatible = model.load_state_dict(state, strict=True)
        if incompatible is not None:
            print("  load:", incompatible)

        tr_eeg, tr_keys = load_eeg_split(data_path, sub, "train")
        te_eeg, te_keys = load_eeg_split(data_path, sub, "test")
        eeg_train[sub] = extract_eeg_for_subject(
            model, tr_eeg, tr_keys, device, args.batch_size, subject=sub
        )
        eeg_train[sub]["ckpt"] = ckpt
        eeg_test[sub] = extract_eeg_for_subject(
            model, te_eeg, te_keys, device, args.batch_size, subject=sub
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

    train_out = os.path.join(args.out_dir, "eeg_train.pt")
    test_out = os.path.join(args.out_dir, "eeg_test.pt")
    torch.save(eeg_train, train_out)
    torch.save(eeg_test, test_out)
    print("saved", train_out)
    print("saved", test_out)

    # point recon later stages at the same CLIP space
    clip_dst = os.path.join(args.out_dir, "image_clip_vit_h.pt")
    if os.path.isfile(args.clip_pt) and not os.path.isfile(clip_dst):
        try:
            os.symlink(os.path.abspath(args.clip_pt), clip_dst)
        except OSError:
            shutil.copy2(args.clip_pt, clip_dst)
        print("linked/copied CLIP ->", clip_dst)

    meta = {
        "series": "R13",
        "stage": "R13.1_export",
        "run_dir": run_dir,
        "eeg_temporal": "win6_uneq_conv",
        "image_supervise": "clip",
        "image_encoder": "open_clip ViT-H-14 (same as IP-Adapter SDXL vit-h)",
        "windows": [list(w) for w in EEG_TEMPORAL_WINDOWS["win6_unequal_overlap"]],
        "clip_pt": args.clip_pt,
        "note": "Z_E already aligned to CLIP; no RN50→CLIP MLP needed for R13.2+",
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("DONE R13 export ->", args.out_dir)


if __name__ == "__main__":
    main()
