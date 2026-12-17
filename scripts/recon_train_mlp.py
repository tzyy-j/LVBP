"""Direct EEG→CLIP MLP baseline (Exp-R4.5). No diffusion prior, no SDXL in training.

  Linear(1024,2048) → GELU → Linear(2048,1024) → L2 Normalize
  Loss: 1 - cos(pred, Z_I)

Uses the same concept-grouped split_manifest as recon_train_prior.py.
Saves mlp_best_semantic.pth / mlp_last.pth and pred embeds compatible with
recon_generate_sdxl.py --embeds_dir.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from recon_common import normalize_image_id, semantic_report_per_subject
from recon_train_prior import gather_split, ensure_split_manifest


class MLPMapper(nn.Module):
    def __init__(self, dim=1024, hidden=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, z_e):
        x = self.net(z_e)
        return F.normalize(x, dim=-1)


class PairDS(Dataset):
    def __init__(self, z_e, z_i, subjects=None, image_ids=None):
        self.z_e, self.z_i = z_e, z_i
        self.subjects, self.image_ids = subjects, image_ids

    def __len__(self):
        return self.z_e.shape[0]

    def __getitem__(self, i):
        out = {"z_e": self.z_e[i], "z_i": self.z_i[i]}
        if self.subjects is not None:
            out["subject"] = int(self.subjects[i])
        if self.image_ids is not None:
            out["image_id"] = self.image_ids[i]
        return out


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_mlp")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    fh = logging.FileHandler(os.path.join(path, "train.log"), encoding="utf-8")
    sh = logging.StreamHandler()
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature_dir", default=os.path.join(ROOT, "logs", "recon_cache", "features"))
    p.add_argument(
        "--split_manifest",
        default=os.path.join(ROOT, "logs", "recon_cache", "split_manifest.json"),
    )
    p.add_argument("--group_by", choices=["concept", "image"], default="concept")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=21)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "recon_mlp", time.strftime("%Y-%m-%d-%H-%M")
    )
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    eeg_train = torch.load(os.path.join(args.feature_dir, "eeg_train.pt"), weights_only=False)
    img_emb = torch.load(os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False)
    img_emb = {normalize_image_id(k): v for k, v in img_emb.items()}
    z_e, f_e, z_i, image_ids, concepts, subjects = gather_split(eeg_train, img_emb)
    del f_e  # unused for MLP

    man = ensure_split_manifest(
        args.split_manifest, image_ids, concepts, subjects.tolist(),
        args.val_ratio, args.seed, args.group_by, logger,
    )
    with open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    tr_idx, val_idx = man["train_indices"], man["val_indices"]

    train_loader = DataLoader(
        PairDS(z_e[tr_idx], z_i[tr_idx], subjects[tr_idx], [image_ids[i] for i in tr_idx]),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_z_e, val_z_i = z_e[val_idx], z_i[val_idx]
    val_subs = subjects[val_idx].tolist()
    val_imgs = [image_ids[i] for i in val_idx]

    model = MLPMapper().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_cos = -1.0
    history = []

    for epoch in range(args.epochs):
        model.train()
        loss_sum, n = 0.0, 0
        for batch in tqdm.tqdm(train_loader, desc="epoch {}".format(epoch)):
            pred = model(batch["z_e"].to(device))
            tgt = F.normalize(batch["z_i"].to(device), dim=-1)
            loss = (1.0 - (pred * tgt).sum(dim=-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * pred.shape[0]
            n += pred.shape[0]
        train_loss = loss_sum / max(n, 1)

        model.eval()
        with torch.no_grad():
            pred_v = model(val_z_e.to(device)).cpu()
            sem = semantic_report_per_subject(pred_v, val_z_i, val_subs, val_imgs, seed=0)
        logger.info(
            "epoch={} train_loss={:.4f} val_cos={:.4f} 2way={:.4f} top1={:.4f} top5={:.4f}".format(
                epoch, train_loss, sem["cos_mean"], sem["two_way"], sem["top1"], sem["top5"]
            )
        )
        history.append({"epoch": epoch, "train_loss": train_loss, **{k: sem[k] for k in
                        ("cos_mean", "two_way", "top1", "top5")}})

        blob = {
            "model": model.state_dict(),
            "mode": "mlp",
            "epoch": epoch,
            "val_cos": sem["cos_mean"],
            "image_embed_scale": 1.0,
            "feature_dir": os.path.abspath(args.feature_dir),
            "split_manifest": os.path.abspath(args.split_manifest),
            "seed": args.seed,
            "semantic": sem,
        }
        torch.save(blob, os.path.join(out_dir, "mlp_last.pth"))
        if sem["cos_mean"] > best_cos:
            best_cos = sem["cos_mean"]
            torch.save(blob, os.path.join(out_dir, "mlp_best_semantic.pth"))
            torch.save(blob, os.path.join(out_dir, "prior_best_semantic.pth"))  # alias
            logger.info("saved mlp_best_semantic.pth val_cos={:.4f}".format(best_cos))

    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    logger.info("DONE best_cos={:.4f} -> {}".format(best_cos, out_dir))
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
