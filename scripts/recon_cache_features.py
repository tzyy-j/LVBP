"""Cache reconstruction features once (shared by R1/R2).

Outputs under --out_dir (default: logs/recon_cache/features):
  eeg_train.pt / eeg_test.pt:
    {sub: {'z_e': N×1024, 'f_e': N×6×25×10, 'keys': list[str]}}
  image_clip_vit_h.pt:
    {rel_path: 1024-d tensor} for all train+test image keys seen

Usage:
  python scripts/recon_cache_features.py \\
    --ckpt_root logs/main_eeg.py/rgb_disk_lf10_hf6_dyn_ctx_ld1p0_eeg_win6_uneq_conv_k10_s21
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "preprocess"))

import models
from models.Encoder import EEG_TEMPORAL_WINDOWS

SELECT_CHS = [
    "Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3",
    "F1", "F2", "F4", "F6", "F8", "FT9", "FT7", "FC5", "FC3", "FC1",
    "FCz", "FC2", "FC4", "FC6", "FT8", "FT10", "T7", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "T8", "TP9", "TP7", "CP5", "CP3", "CP1",
    "CPz", "CP2", "CP4", "CP6", "TP8", "TP10", "P7", "P5", "P3", "P1",
    "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "Oz", "O2",
]
ALL_CHS = [
    "Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3",
    "F1", "F2", "F4", "F6", "F8", "FT9", "FT7", "FC5", "FC3", "FC1",
    "FCz", "FC2", "FC4", "FC6", "FT8", "FT10", "T7", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "T8", "TP9", "TP7", "CP5", "CP3", "CP1",
    "CPz", "CP2", "CP4", "CP6", "TP8", "TP10", "P7", "P5", "P3", "P1",
    "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "Oz", "O2",
]


def latest_run_dir(ckpt_root: str) -> str:
    if os.path.isfile(ckpt_root):
        return os.path.dirname(ckpt_root)
    # accept either the experiment folder or a timestamp subfolder
    subs = [
        d for d in glob.glob(os.path.join(ckpt_root, "*"))
        if os.path.isdir(d)
    ]
    if not subs:
        if glob.glob(os.path.join(ckpt_root, "*_select.pth")):
            return ckpt_root
        raise FileNotFoundError("no run dir under {}".format(ckpt_root))
    subs.sort(key=os.path.getmtime, reverse=True)
    return subs[0]


def load_eeg_split(data_path: str, sub: int, split: str):
    idx = [ALL_CHS.index(c) for c in SELECT_CHS]
    pt = os.path.join(data_path, "preprocess_data", "sub-{:02d}".format(sub), "{}.pt".format(split))
    blob = torch.load(pt, weights_only=False, map_location="cpu")
    eeg = torch.from_numpy(blob["eeg"]).float()
    # main_eeg: eeg[:,:,selected_idx].mean(axis=1)  -> (N, C, T)
    eeg = eeg[:, :, idx].mean(dim=1)
    eeg = eeg[:, :, 0:250]
    keys = [str(k).replace("\\", "/") for k in blob["img"][:, 0]]
    return eeg, keys


def build_model(device):
    model = models.Brain_Visual_Encoder_EEG(
        len(SELECT_CHS),
        1024,
        250,
        fusion_mode="dyn_ctx",
        lambda_dyn=1.0,
        eeg_temporal="win6_uneq_conv",
        eeg_pool_len=10,
    ).to(device)
    return model


def extract_eeg_for_subject(model, eeg, keys, device, batch_size=64):
    model.eval()
    z_list, f_list = [], []
    with torch.no_grad():
        for i in range(0, len(eeg), batch_size):
            xb = eeg[i : i + batch_size].to(device)
            z_e, f_e = model.encode_for_reconstruction(xb)
            z_e = z_e / z_e.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            z_list.append(z_e.cpu())
            f_list.append(f_e.cpu())
    return {
        "z_e": torch.cat(z_list, 0),
        "f_e": torch.cat(f_list, 0),
        "keys": keys,
    }


def get_open_clip_vit_h(workspace_root: str, device):
    import open_clip

    local = os.path.join(
        workspace_root, "pretrained", "open_clip", "ViT-H-14", "open_clip_pytorch_model.bin"
    )
    if os.path.isfile(local):
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained=local
        )
    else:
        # fallback: laion2b (needs download once)
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained="laion2b_s32b_b79k"
        )
    model = model.to(device).eval()
    return model, preprocess


def extract_image_embeds(model, preprocess, image_root: str, keys, device, batch_size=32):
    out = {}
    uniq = sorted(set(keys))
    with torch.no_grad():
        for i in tqdm.tqdm(range(0, len(uniq), batch_size), desc="clip_vit_h"):
            batch_keys = uniq[i : i + batch_size]
            imgs = []
            ok_keys = []
            for k in batch_keys:
                path = os.path.join(image_root, k)
                if not os.path.isfile(path):
                    # try without leading split folder quirks
                    continue
                imgs.append(preprocess(Image.open(path).convert("RGB")))
                ok_keys.append(k)
            if not imgs:
                continue
            x = torch.stack(imgs, 0).to(device)
            feat = model.encode_image(x)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            for j, k in enumerate(ok_keys):
                out[k] = feat[j].float().cpu()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ckpt_root",
        required=True,
        help="main_eeg log folder containing *_subject*_select.pth (or its parent)",
    )
    p.add_argument("--out_dir", default=None)
    p.add_argument("--seed_tag", default="s21")
    p.add_argument("--batch_size", type=int, default=64)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    image_root = os.path.join(data_path, "image_set")
    out_dir = args.out_dir or os.path.join(ROOT, "logs", "recon_cache", "features")
    os.makedirs(out_dir, exist_ok=True)

    run_dir = latest_run_dir(args.ckpt_root)
    print("ckpt run_dir:", run_dir)

    model = build_model(device)
    eeg_train, eeg_test = {}, {}
    all_keys = []

    for sub in range(1, 11):
        ckpt = os.path.join(
            run_dir, "Brain_Visual_Encoder_EEG_subject{}_select.pth".format(sub)
        )
        if not os.path.isfile(ckpt):
            # try any *subject{N}_select.pth
            hits = glob.glob(os.path.join(run_dir, "*subject{}_select.pth".format(sub)))
            if not hits:
                raise FileNotFoundError(ckpt)
            ckpt = hits[0]
        print("load", ckpt)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state, strict=True)

        tr_eeg, tr_keys = load_eeg_split(data_path, sub, "train")
        te_eeg, te_keys = load_eeg_split(data_path, sub, "test")
        eeg_train[sub] = extract_eeg_for_subject(model, tr_eeg, tr_keys, device, args.batch_size)
        eeg_test[sub] = extract_eeg_for_subject(model, te_eeg, te_keys, device, args.batch_size)
        all_keys.extend(tr_keys)
        all_keys.extend(te_keys)
        print(
            "  sub{:02d} train {} test {} f_e {}".format(
                sub,
                tuple(eeg_train[sub]["z_e"].shape),
                tuple(eeg_test[sub]["z_e"].shape),
                tuple(eeg_train[sub]["f_e"].shape),
            )
        )

    train_out = os.path.join(out_dir, "eeg_train.pt")
    test_out = os.path.join(out_dir, "eeg_test.pt")
    torch.save(eeg_train, train_out)
    torch.save(eeg_test, test_out)
    print("saved", train_out)
    print("saved", test_out)

    print("extract CLIP ViT-H/14 image embeds ...")
    clip_model, preprocess = get_open_clip_vit_h(os.path.dirname(ROOT), device)
    img_emb = extract_image_embeds(
        clip_model, preprocess, image_root, all_keys, device
    )
    img_out = os.path.join(out_dir, "image_clip_vit_h.pt")
    torch.save(img_emb, img_out)
    print("saved", img_out, "n_images=", len(img_emb))

    meta = {
        "run_dir": run_dir,
        "eeg_temporal": "win6_uneq_conv",
        "freq_config": "rgb_disk_lf10_hf6",
        "fusion_mode": "dyn_ctx",
        "lambda_dyn": 1.0,
        "windows": EEG_TEMPORAL_WINDOWS["win6_unequal_overlap"],
        "image_encoder": "open_clip ViT-H-14 (IP-Adapter SDXL vit-h compatible, 1024-d)",
        "n_train_imgs": len(img_emb),
    }
    torch.save(meta, os.path.join(out_dir, "meta.pt"))
    print("DONE cache ->", out_dir)


if __name__ == "__main__":
    main()
