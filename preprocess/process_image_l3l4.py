"""Offline RN50 Layer3(GAP)+Layer4(attn) features for Exp3 hierarchical fusion.

Saves 2048-d = concat(L3_1024, L4_1024) per view under:
  MultiFreq_<cfg>_L3L4_RN50_{train,test}.pt

Usage:
  python preprocess/process_image_l3l4.py --config rgb_disk_lf6_hf6
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from PIL import Image
from torchvision import transforms
import open_clip

from freq_views import build_bank, get_experiment_config, view_keys
from process_image import ALL_CONFIGS, collect_paths, get_open_clip_weight

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE_ROOT = os.path.dirname(_CODE_ROOT)


class MakeL3L4Dataset(nn.Module):
    def __init__(self, config_name: str, model_name="RN50"):
        super().__init__()
        self.vlmodel, _, _ = open_clip.create_model_and_transforms(
            model_name,
            pretrained=get_open_clip_weight(model_name),
        )
        self.vlmodel.eval()
        self.freq_bank = build_bank(config_name)
        self.view_keys = list(self.freq_bank.view_keys)
        self.to_tensor = transforms.Compose(
            [transforms.Resize((224, 224)), transforms.ToTensor()]
        )
        self.clip_norm = transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )
        self._l3 = None
        self._hook = self.vlmodel.visual.layer3.register_forward_hook(self._save_l3)

    def _save_l3(self, module, inputs, output):
        self._l3 = output

    @torch.no_grad()
    def encode_all_views(self, base_path, image_paths, batch_size=16):
        self.vlmodel.eval()
        self.freq_bank.eval()
        feat_device = next(self.vlmodel.parameters()).device
        out = {k: {} for k in self.view_keys}

        for i in tqdm.tqdm(range(0, len(image_paths), batch_size), desc="extract_l3l4"):
            batch_paths = image_paths[i : i + batch_size]
            rgbs = []
            for rel in batch_paths:
                img = Image.open(os.path.join(base_path, rel)).convert("RGB")
                rgbs.append(self.to_tensor(img))
            rgb = torch.stack(rgbs, dim=0).to(feat_device)
            views = self.freq_bank(rgb)

            for key in self.view_keys:
                x = self.clip_norm(views[key])
                l4 = self.vlmodel.encode_image(x)
                l3_map = self._l3
                l3 = F.adaptive_avg_pool2d(l3_map, 1).flatten(1)
                l3 = l3 / l3.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                l4 = l4 / l4.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                feat = torch.cat([l3, l4], dim=-1)  # B, 2048
                for j, rel in enumerate(batch_paths):
                    out[key][rel] = feat[j].float().cpu()
        return out


def extract_l3l4(config_name: str, force: bool = False):
    cfg = get_experiment_config(config_name)
    if cfg.get("is_multiblur"):
        raise ValueError("L3L4 extract not supported for multiblur")
    base_tag = cfg["feature_tag"]
    # MultiFreq_rgb_disk_lf6_hf6_RN50 -> MultiFreq_rgb_disk_lf6_hf6_L3L4_RN50
    if base_tag.endswith("_RN50"):
        tag = base_tag[:-5] + "_L3L4_RN50"
    else:
        tag = base_tag + "_L3L4"

    data_root = os.path.join(_WORKSPACE_ROOT, "data", "things-eeg")
    base_path = os.path.join(data_root, "image_set")
    save_dir = os.path.join(data_root, "Image_feature")
    os.makedirs(save_dir, exist_ok=True)
    train_out = os.path.join(save_dir, f"{tag}_train.pt")
    test_out = os.path.join(save_dir, f"{tag}_test.pt")

    if (not force) and os.path.isfile(train_out) and os.path.isfile(test_out):
        print(f"[skip extract L3L4] exists: {tag}")
        return tag

    print(f"[extract L3L4] {config_name}: {cfg['desc']}")
    keys = view_keys(config_name)
    print(f"  views({len(keys)}): {keys}")
    print(f"  feature_tag={tag} dim=2048 (L3 GAP || L4 attn)")

    model = MakeL3L4Dataset(config_name).to(device)
    train_paths = collect_paths(base_path, "train")
    test_paths = collect_paths(base_path, "test")
    print(f"  train={len(train_paths)} test={len(test_paths)}")

    train_feats = model.encode_all_views(base_path, train_paths)
    torch.save(train_feats, train_out)
    print(f"  saved {train_out}")

    test_feats = model.encode_all_views(base_path, test_paths)
    torch.save(test_feats, test_out)
    print(f"  saved {test_out}")
    return tag


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="rgb_disk_lf6_hf6", choices=ALL_CONFIGS)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    extract_l3l4(args.config, force=args.force)
