"""Offline CLIP features for frequency-view experiments (optimized).

One image read + one freq_bank FFT pass per batch, then encode all views.

Usage:
  python preprocess/process_image.py --config rgb_gauss_lf12
  python preprocess/process_image.py --config rgb_disk_lf6_hf6
  python preprocess/process_image.py --config rgb_disk_lf8_hf4
"""

import argparse
import os

import torch
import torch.nn as nn
import tqdm
from PIL import Image
from torchvision import transforms
import open_clip

from freq_views import build_bank, get_experiment_config, list_configs, view_keys

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE_ROOT = os.path.dirname(_CODE_ROOT)
OPEN_CLIP_ROOT = os.path.join(_WORKSPACE_ROOT, "pretrained", "open_clip")

ALL_CONFIGS = [c for c in list_configs() if c != "multiblur"]


def get_open_clip_weight(model_name="RN50"):
    path = os.path.join(OPEN_CLIP_ROOT, model_name, "open_clip_pytorch_model.bin")
    if not os.path.exists(path):
        raise FileNotFoundError("OpenCLIP weight not found: {}".format(path))
    return path


class Make_dataset(nn.Module):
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

    @torch.no_grad()
    def encode_all_views(self, base_path, image_paths, batch_size=32):
        """Return {view_key: {rel_path: feat}} with one FFT bank call per batch."""
        self.vlmodel.eval()
        self.freq_bank.eval()
        feat_device = next(self.vlmodel.parameters()).device
        out = {k: {} for k in self.view_keys}

        for i in tqdm.tqdm(range(0, len(image_paths), batch_size), desc="extract"):
            batch_paths = image_paths[i : i + batch_size]
            rgbs = []
            for rel in batch_paths:
                img = Image.open(os.path.join(base_path, rel)).convert("RGB")
                rgbs.append(self.to_tensor(img))
            rgb = torch.stack(rgbs, dim=0).to(feat_device)

            # one FFT + all masks
            views = self.freq_bank(rgb)
            for key in self.view_keys:
                x = self.clip_norm(views[key])
                feat = self.vlmodel.encode_image(x)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                for j, rel in enumerate(batch_paths):
                    out[key][rel] = feat[j].float().cpu()
        return out


def _rel_image_path(root, base_path, file):
    return os.path.relpath(os.path.join(root, file), base_path).replace("\\", "/")


def collect_paths(base_path, split):
    split_dir = os.path.join(base_path, "{}_images".format(split))
    paths = []
    for root, _, files in os.walk(split_dir):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif")):
                paths.append(_rel_image_path(root, base_path, file))
    paths.sort()
    return paths


def extract_one(config_name: str, force: bool = False):
    cfg = get_experiment_config(config_name)
    if cfg.get("is_multiblur"):
        raise ValueError("multiblur uses existing MultiBlur_RN50_*.pt; no re-extract")
    tag = cfg["feature_tag"]
    data_root = os.path.join(_WORKSPACE_ROOT, "data", "things-eeg")
    base_path = os.path.join(data_root, "image_set")
    save_dir = os.path.join(data_root, "Image_feature")
    os.makedirs(save_dir, exist_ok=True)
    train_out = os.path.join(save_dir, f"{tag}_train.pt")
    test_out = os.path.join(save_dir, f"{tag}_test.pt")

    if (not force) and os.path.isfile(train_out) and os.path.isfile(test_out):
        print(f"[skip extract] exists: {tag}")
        return tag

    print(f"[extract] {config_name}: {cfg['desc']}")
    print(f"  mask_type={cfg['mask_type']} channel_mode={cfg['channel_mode']}")
    print(f"  lf_params={list(cfg['lf_params'])}")
    print(f"  mf_params={list(cfg.get('mf_params') or ())}")
    print(f"  hf_params={list(cfg['hf_params'])}")
    print(f"  hf_enhance_alpha={cfg.get('hf_enhance_alpha')}")
    print(f"  include_orig={cfg['include_orig']}")
    keys = view_keys(config_name)
    print(f"  views({len(keys)}): {keys}")

    model = Make_dataset(config_name).to(device)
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
    p.add_argument("--config", required=True, choices=ALL_CONFIGS)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    extract_one(args.config, force=args.force)
