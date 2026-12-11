"""Offline CLIP features for frequency-view experiments.

Usage:
  python preprocess/process_image.py --config lf6_hf6_orig
  python preprocess/process_image.py --config lf6_hf3
  python preprocess/process_image.py --config lf12
"""

import argparse
import os

import torch
import torch.nn as nn
import tqdm
from PIL import Image
from torchvision import transforms
import open_clip

from freq_views import build_bank, get_experiment_config, view_keys

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE_ROOT = os.path.dirname(_CODE_ROOT)
OPEN_CLIP_ROOT = os.path.join(_WORKSPACE_ROOT, "pretrained", "open_clip")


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
        self.to_tensor = transforms.Compose(
            [transforms.Resize((224, 224)), transforms.ToTensor()]
        )
        self.clip_norm = transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )

    @torch.no_grad()
    def encode_paths(self, base_path, image_paths, view_key, batch_size=64):
        self.vlmodel.eval()
        self.freq_bank.eval()
        feat_device = next(self.vlmodel.parameters()).device
        out = {}
        for i in tqdm.tqdm(range(0, len(image_paths), batch_size), desc=view_key):
            batch_paths = image_paths[i : i + batch_size]
            rgbs = []
            for rel in batch_paths:
                img = Image.open(os.path.join(base_path, rel)).convert("RGB")
                rgbs.append(self.to_tensor(img))
            rgb = torch.stack(rgbs, dim=0).to(feat_device)
            views = self.freq_bank(rgb)
            x = self.clip_norm(views[view_key])
            feat = self.vlmodel.encode_image(x)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            for j, rel in enumerate(batch_paths):
                out[rel] = feat[j].float().cpu()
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
    print(f"  lf_radii={list(cfg['lf_radii'])}")
    print(f"  hf_radii={list(cfg['hf_radii'])}")
    print(f"  include_orig={cfg['include_orig']}")
    keys = view_keys(config_name)
    print(f"  views({len(keys)}): {keys}")

    model = Make_dataset(config_name).to(device)
    train_paths = collect_paths(base_path, "train")
    test_paths = collect_paths(base_path, "test")
    print(f"  train={len(train_paths)} test={len(test_paths)}")

    train_feats = {k: model.encode_paths(base_path, train_paths, k) for k in keys}
    torch.save(train_feats, train_out)
    print(f"  saved {train_out}")

    test_feats = {k: model.encode_paths(base_path, test_paths, k) for k in keys}
    torch.save(test_feats, test_out)
    print(f"  saved {test_out}")
    return tag


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        required=True,
        choices=["lf6_hf6_orig", "lf6_hf3", "lf12"],
    )
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    extract_one(args.config, force=args.force)
