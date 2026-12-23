"""Direct EEG→CLIP MLP training (Exp-R4.5 / R5 / R6). No diffusion prior, no SDXL.

Modes
-----
mlp        : R4.5 — MLP(Z_E)
mlp_st     : R5   — MLP(Z_E + γ · SpatioTemporalEncode(F_E))
mlp_static : R6   — MLP(Z_E + γ · StaticWindowFusion(F_E))

Protocol matches R4.5: same concept-grouped split_manifest, cos loss,
semantic model selection (val_cos), mlp_best_semantic.pth.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_mlp import (  # noqa: E402
    MLP_MODES,
    MLPMapper,
    build_mlp_mapper,
    load_mlp_head_from_ckpt,
    mlp_forward,
    normalize_mlp_mode,
)
from recon_common import normalize_image_id, semantic_report_per_subject  # noqa: E402
from recon_train_prior import gather_split, ensure_split_manifest  # noqa: E402

# Back-compat for recon_generate_sdxl imports
__all__ = ["MLPMapper", "build_mlp_mapper", "mlp_forward", "MLP_MODES"]


class PairDS(Dataset):
    def __init__(self, z_e, f_e, z_i, subjects=None, image_ids=None):
        self.z_e, self.f_e, self.z_i = z_e, f_e, z_i
        self.subjects, self.image_ids = subjects, image_ids

    def __len__(self):
        return self.z_e.shape[0]

    def __getitem__(self, i):
        out = {"z_e": self.z_e[i], "f_e": self.f_e[i], "z_i": self.z_i[i]}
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
    p.add_argument("--mode", choices=list(MLP_MODES), default="mlp")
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
    p.add_argument(
        "--init_mlp_ckpt",
        default=None,
        help="R4.5 mlp_best_semantic.pth: copy MLP head into R5/R6 so γ=0 matches R4.5",
    )
    args = p.parse_args()

    mode = normalize_mlp_mode(args.mode)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "recon_{}".format(mode), time.strftime("%Y-%m-%d-%H-%M")
    )
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    eeg_train = torch.load(os.path.join(args.feature_dir, "eeg_train.pt"), weights_only=False)
    img_emb = torch.load(os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False)
    img_emb = {normalize_image_id(k): v for k, v in img_emb.items()}
    z_e, f_e, z_i, image_ids, concepts, subjects = gather_split(eeg_train, img_emb)
    logger.info(
        "mode=%s pairs=%d z_e=%s f_e=%s",
        mode, z_e.shape[0], tuple(z_e.shape), tuple(f_e.shape),
    )

    man = ensure_split_manifest(
        args.split_manifest, image_ids, concepts, subjects.tolist(),
        args.val_ratio, args.seed, args.group_by, logger,
    )
    with open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    tr_idx, val_idx = man["train_indices"], man["val_indices"]

    train_loader = DataLoader(
        PairDS(
            z_e[tr_idx], f_e[tr_idx], z_i[tr_idx],
            subjects[tr_idx], [image_ids[i] for i in tr_idx],
        ),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_z_e, val_f_e, val_z_i = z_e[val_idx], f_e[val_idx], z_i[val_idx]
    val_subs = subjects[val_idx].tolist()
    val_imgs = [image_ids[i] for i in val_idx]

    model = build_mlp_mapper(mode).to(device)
    if args.init_mlp_ckpt:
        if not os.path.isfile(args.init_mlp_ckpt):
            raise FileNotFoundError("init_mlp_ckpt not found: {}".format(args.init_mlp_ckpt))
        load_mlp_head_from_ckpt(model, args.init_mlp_ckpt)
        logger.info("loaded MLP head from %s (γ / temporal left as init)", args.init_mlp_ckpt)
        if mode != "mlp" and hasattr(model, "gamma"):
            # sanity: γ=0 → output equals bare MLP(z_e)
            with torch.no_grad():
                z0 = F.normalize(torch.randn(2, 1024), dim=-1).to(device)
                f0 = torch.randn(2, 6, 25, 10, device=device)
                a = mlp_forward(model, z0, f0)
                b = model.mlp(z0)
                if not torch.allclose(a, b, atol=1e-5):
                    raise RuntimeError("after init_mlp_ckpt, γ=0 forward != MLP(z_e)")
                logger.info("verified γ=0 forward == MLP(z_e)")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_cos = -1.0
    history = []

    for epoch in range(args.epochs):
        model.train()
        loss_sum, n = 0.0, 0
        for batch in tqdm.tqdm(train_loader, desc="{} epoch {}".format(mode, epoch)):
            pred = mlp_forward(
                model, batch["z_e"].to(device), batch["f_e"].to(device)
            )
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
            pred_v = mlp_forward(
                model, val_z_e.to(device), val_f_e.to(device)
            ).cpu()
            sem = semantic_report_per_subject(pred_v, val_z_i, val_subs, val_imgs, seed=0)
        gamma = None
        if hasattr(model, "gamma") and model.gamma is not None:
            gamma = float(model.gamma.detach().cpu())
        logger.info(
            "epoch={} train_loss={:.4f} val_cos={:.4f} 2way={:.4f} top1={:.4f} top5={:.4f}"
            "{}".format(
                epoch, train_loss, sem["cos_mean"], sem["two_way"], sem["top1"], sem["top5"],
                " gamma={:.4f}".format(gamma) if gamma is not None else "",
            )
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "gamma": gamma,
            **{k: sem[k] for k in ("cos_mean", "two_way", "top1", "top5")},
        }
        history.append(row)

        blob = {
            "model": model.state_dict(),
            "mode": mode,
            "epoch": epoch,
            "val_cos": sem["cos_mean"],
            "image_embed_scale": 1.0,
            "feature_dir": os.path.abspath(args.feature_dir),
            "split_manifest": os.path.abspath(args.split_manifest),
            "seed": args.seed,
            "semantic": sem,
            "gamma": gamma,
            "init_mlp_ckpt": (
                os.path.abspath(args.init_mlp_ckpt) if args.init_mlp_ckpt else None
            ),
        }
        torch.save(blob, os.path.join(out_dir, "mlp_last.pth"))
        if sem["cos_mean"] > best_cos:
            best_cos = sem["cos_mean"]
            torch.save(blob, os.path.join(out_dir, "mlp_best_semantic.pth"))
            torch.save(blob, os.path.join(out_dir, "prior_best_semantic.pth"))  # alias
            logger.info("saved mlp_best_semantic.pth val_cos={:.4f}".format(best_cos))

    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    logger.info("DONE mode=%s best_cos={:.4f} -> {}".format(mode, best_cos, out_dir))
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
