"""Train diffusion prior R1 / R2 on cached features.

R1: C = Z_E
R2: C = Z_E + gamma * TemporalAttention(t, F_E)

Usage:
  python scripts/recon_train_prior.py --mode r1 --feature_dir logs/recon_cache/features
  python scripts/recon_train_prior.py --mode r2 --feature_dir logs/recon_cache/features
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
from torch.utils.data import DataLoader, Dataset
import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.recon_prior import PriorWithEEGCondition


class ReconPriorDataset(Dataset):
    def __init__(self, z_e, f_e, z_i):
        assert len(z_e) == len(f_e) == len(z_i)
        self.z_e = z_e
        self.f_e = f_e
        self.z_i = z_i

    def __len__(self):
        return self.z_e.shape[0]

    def __getitem__(self, idx):
        return {
            "z_e": self.z_e[idx],
            "f_e": self.f_e[idx],
            "z_i": self.z_i[idx],
        }


def gather_split(eeg_dict, img_emb, subjects=None):
    if subjects is None:
        subjects = sorted(eeg_dict.keys())
    zs, fs, imgs, miss = [], [], [], 0
    for sub in subjects:
        blob = eeg_dict[sub]
        keys = blob["keys"]
        for i, k in enumerate(keys):
            if k not in img_emb:
                miss += 1
                continue
            zs.append(blob["z_e"][i])
            fs.append(blob["f_e"][i])
            imgs.append(img_emb[k])
    if miss:
        print("warning: missing image embeds:", miss)
    return torch.stack(zs, 0), torch.stack(fs, 0), torch.stack(imgs, 0)


def get_scheduler():
    try:
        from diffusers.schedulers import DDPMScheduler

        return DDPMScheduler(num_train_timesteps=1000)
    except Exception:
        return None


class SimpleDDPM:
    """Minimal DDPM noise schedule if diffusers is unavailable."""

    def __init__(self, num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.num_train_timesteps = num_train_timesteps
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def add_noise(self, original, noise, timesteps):
        # timesteps: (B,) long
        device = original.device
        ac = self.alphas_cumprod.to(device)
        a = ac[timesteps].view(-1, *([1] * (original.dim() - 1)))
        return a.sqrt() * original + (1.0 - a).sqrt() * noise


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_prior")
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
    p.add_argument("--mode", choices=["r1", "r2"], required=True)
    p.add_argument("--feature_dir", default=os.path.join(ROOT, "logs", "recon_cache", "features"))
    p.add_argument("--out_dir", default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--cfg_drop", type=float, default=0.1, help="prob drop condition (CFG train)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "recon_{}".format(args.mode), time.strftime("%Y-%m-%d-%H-%M")
    )
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    eeg_train = torch.load(os.path.join(args.feature_dir, "eeg_train.pt"), weights_only=False)
    img_emb = torch.load(os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False)
    z_e, f_e, z_i = gather_split(eeg_train, img_emb)
    logger.info("train pairs: {} z_e={} f_e={} z_i={}".format(
        z_e.shape[0], tuple(z_e.shape), tuple(f_e.shape), tuple(z_i.shape)))

    n = z_e.shape[0]
    perm = torch.randperm(n)
    n_val = max(1, int(n * args.val_ratio))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    train_set = ReconPriorDataset(z_e[tr_idx], f_e[tr_idx], z_i[tr_idx])
    val_set = ReconPriorDataset(z_e[val_idx], f_e[val_idx], z_i[val_idx])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    model = PriorWithEEGCondition(mode=args.mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = get_scheduler()
    if sched is None:
        logger.info("diffusers not found; using SimpleDDPM schedule")
        noise_sched = SimpleDDPM()
        num_train_timesteps = noise_sched.num_train_timesteps
    else:
        noise_sched = sched
        num_train_timesteps = sched.config.num_train_timesteps

    best_val = float("inf")
    history = []

    for epoch in range(args.epochs):
        model.train()
        loss_sum, n_batch = 0.0, 0
        for batch in tqdm.tqdm(train_loader, desc="epoch {}".format(epoch)):
            z_e_b = batch["z_e"].to(device)
            f_e_b = batch["f_e"].to(device)
            z_i_b = batch["z_i"].to(device)
            B = z_i_b.shape[0]
            noise = torch.randn_like(z_i_b)
            t = torch.randint(0, num_train_timesteps, (B,), device=device)
            noisy = noise_sched.add_noise(z_i_b, noise, t)
            drop = torch.rand(1).item() < args.cfg_drop
            pred = model(noisy, t, z_e_b, f_e_b, drop_cond=drop)
            loss = nn.functional.mse_loss(pred, noise)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item()
            n_batch += 1
        train_loss = loss_sum / max(n_batch, 1)

        model.eval()
        v_sum, v_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                z_e_b = batch["z_e"].to(device)
                f_e_b = batch["f_e"].to(device)
                z_i_b = batch["z_i"].to(device)
                B = z_i_b.shape[0]
                noise = torch.randn_like(z_i_b)
                t = torch.randint(0, num_train_timesteps, (B,), device=device)
                noisy = noise_sched.add_noise(z_i_b, noise, t)
                pred = model(noisy, t, z_e_b, f_e_b, drop_cond=False)
                v_sum += nn.functional.mse_loss(pred, noise).item()
                v_n += 1
        val_loss = v_sum / max(v_n, 1)
        gamma = float(model.gamma.detach().cpu()) if model.gamma is not None else 0.0
        logger.info(
            "epoch={} train_mse={:.6f} val_mse={:.6f} gamma={:.4f}".format(
                epoch, train_loss, val_loss, gamma
            )
        )
        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss, "gamma": gamma})

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"model": model.state_dict(), "mode": args.mode, "epoch": epoch, "val_mse": val_loss},
                os.path.join(out_dir, "prior_best.pth"),
            )
            logger.info("saved prior_best.pth val_mse={:.6f}".format(val_loss))

        torch.save(
            {"model": model.state_dict(), "mode": args.mode, "epoch": epoch, "val_mse": val_loss},
            os.path.join(out_dir, "prior_last.pth"),
        )

    logger.info("===============================================================")
    logger.info("Prior training finished mode={}".format(args.mode))
    logger.info("BEST val_mse: {:.6f}".format(best_val))
    logger.info("===============================================================")
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
