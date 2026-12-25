"""Cache Stage1 D2-fused RN50 image features (true get_image_feature targets).

Writes: logs/r14_cache/image_fused_rn50.pt  {image_id: FloatTensor[1024]}

Does not touch R13 SDXL paths.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import torch
import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "preprocess"))

import models  # noqa: E402
from freq_views import view_keys  # noqa: E402
from recon_cache_features import latest_run_dir  # noqa: E402
from recon_common import normalize_image_id  # noqa: E402


SELECT_CHS_N = 63


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ckpt_root",
        required=True,
        help="Stage1 folder with Brain_Visual_Encoder_EEG_subject*_select.pth",
    )
    p.add_argument(
        "--freq_config",
        default="rgb_disk_lf10_hf6",
    )
    p.add_argument(
        "--feature_tag",
        default="MultiFreq_rgb_disk_lf10_hf6_RN50",
    )
    p.add_argument(
        "--out_pt",
        default=os.path.join(ROOT, "logs", "r14_cache", "image_fused_rn50.pt"),
    )
    p.add_argument("--subject", type=int, default=1, help="which subject's image-branch weights")
    p.add_argument("--batch_size", type=int, default=256)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    levels = view_keys(args.freq_config)
    run_dir = latest_run_dir(args.ckpt_root)
    ckpt = os.path.join(
        run_dir, "Brain_Visual_Encoder_EEG_subject{}_select.pth".format(args.subject)
    )
    if not os.path.isfile(ckpt):
        hits = glob.glob(os.path.join(run_dir, "*subject{}_select.pth".format(args.subject)))
        ckpt = hits[0]
    print("image-branch ckpt:", ckpt)

    model = models.Brain_Visual_Encoder_EEG(
        SELECT_CHS_N,
        1024,
        250,
        fusion_mode="dyn_ctx",
        lambda_dyn=1.0,
        eeg_temporal="win6_uneq_conv",
        eeg_pool_len=10,
        max_freq_views=max(50, len(levels) + 8),
    ).to(device)
    if hasattr(model, "set_view_kinds"):
        model.set_view_kinds(levels)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state, strict=False)
    model.eval()

    # merge train+test feature dicts
    feats = {}
    for split in ("train", "test"):
        pt = os.path.join(data_path, "Image_feature", "{}_{}.pt".format(args.feature_tag, split))
        if not os.path.isfile(pt):
            print("skip missing", pt)
            continue
        blob = torch.load(pt, weights_only=False, map_location="cpu")
        # collect keys from first level
        sample_lv = levels[0]
        keys = sorted(normalize_image_id(k) for k in blob[sample_lv].keys())
        print(split, "n_keys", len(keys))
        for i in tqdm.tqdm(range(0, len(keys), args.batch_size), desc="fuse_{}".format(split)):
            batch_keys = keys[i : i + args.batch_size]
            views = []
            for lv in levels:
                vs = []
                for k in batch_keys:
                    d = blob[lv]
                    kk = k if k in d else k.replace("/", "\\")
                    if kk not in d:
                        # try reverse
                        kk2 = k.replace("\\", "/")
                        kk = kk2 if kk2 in d else None
                    if kk is None:
                        raise KeyError("{} missing in {}".format(k, lv))
                    vs.append(d[kk].float())
                views.append(torch.stack(vs, 0))  # B,D
            img_list = torch.stack(views, 1).to(device)  # B,N,D
            with torch.no_grad():
                fused = model.get_image_feature(img_list)
                fused = fused / fused.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            for j, k in enumerate(batch_keys):
                feats[normalize_image_id(k)] = fused[j].cpu()

    os.makedirs(os.path.dirname(args.out_pt), exist_ok=True)
    torch.save(feats, args.out_pt)
    print("saved", args.out_pt, "n=", len(feats))


if __name__ == "__main__":
    main()
