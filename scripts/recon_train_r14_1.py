"""Train R14-1A/B/C on cached F_E → predict fused RN50 (or CLIP).

Does not touch R12/R13 SDXL. Checkpoints under logs/recon_exp_r14_1/.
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
import tqdm
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_r14 import build_r14_1, local_token_diagnostics  # noqa: E402
from recon_common import normalize_image_id  # noqa: E402
from recon_train_prior import ensure_split_manifest, gather_split  # noqa: E402
from recon_train_temporal import compute_loss, eval_metrics  # noqa: E402


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("r14_1")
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


def load_targets(target_pt, image_ids, device="cpu"):
    blob = torch.load(target_pt, weights_only=False, map_location="cpu")
    blob = {normalize_image_id(k): v.float() for k, v in blob.items() if torch.is_tensor(v)}
    zs = []
    for k in image_ids:
        kid = normalize_image_id(k)
        if kid not in blob:
            raise KeyError("missing target {}".format(kid))
        zs.append(blob[kid])
    z = torch.stack(zs, 0)
    z_norm = F.normalize(z, dim=-1)
    return z, z_norm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["r14_1a", "r14_1b", "r14_1c"])
    p.add_argument(
        "--feature_dir",
        default=os.path.join(ROOT, "logs", "recon_cache", "features"),
        help="eeg_train.pt with F_E from MultiFreq Stage1",
    )
    p.add_argument(
        "--target_pt",
        default=os.path.join(ROOT, "logs", "r14_cache", "image_fused_rn50.pt"),
        help="fused RN50 (preferred) or CLIP pt",
    )
    p.add_argument(
        "--split_manifest",
        default=os.path.join(ROOT, "logs", "r14_cache", "split_manifest_r14_1.json"),
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--fuse_mode", default="global", choices=["global", "local", "fuse"])
    p.add_argument(
        "--loss",
        default="mse_infonce",
        choices=["cosine", "mse", "mse_infonce"],
        help="match R10 protocol (mse_infonce)",
    )
    p.add_argument("--lambda_nce", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--smoke", action="store_true", help="1 epoch tiny batch forward+loss")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = create_logger(args.out_dir)
    l2_out = args.loss == "cosine"
    cfg = vars(args).copy()
    cfg["l2_out"] = l2_out
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    eeg_train = torch.load(
        os.path.join(args.feature_dir, "eeg_train.pt"), weights_only=False
    )
    # Pair via real fused-target keys so missing images are dropped (not dummy zeros).
    tgt_blob = torch.load(args.target_pt, weights_only=False, map_location="cpu")
    img_keys = {
        normalize_image_id(k): (v.float() if torch.is_tensor(v) else v)
        for k, v in tgt_blob.items()
        if torch.is_tensor(v)
    }
    _ze, f_e, _zi, image_ids, concepts, subjects = gather_split(eeg_train, img_keys)
    z_raw, z_norm = load_targets(args.target_pt, image_ids)
    logger.info("n=%d target=%s f_e=%s loss=%s", len(image_ids), args.target_pt, tuple(f_e.shape), args.loss)

    man = ensure_split_manifest(
        args.split_manifest,
        image_ids,
        concepts,
        subjects.tolist(),
        0.05,
        args.seed,
        "concept",
        logger,
    )
    with open(os.path.join(args.out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    train_idx, val_idx = man["train_indices"], man["val_indices"]

    if args.smoke:
        train_idx = train_idx[: min(256, len(train_idx))]
        val_idx = val_idx[: min(128, len(val_idx))]
        args.epochs = 1
        args.batch_size = min(64, len(train_idx))

    train_ds = TensorDataset(f_e[train_idx], z_raw[train_idx], z_norm[train_idx])
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=not args.smoke,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_f = f_e[val_idx]
    val_raw = z_raw[val_idx]
    val_norm = z_norm[val_idx]
    val_subj = subjects[val_idx].tolist()
    val_ids = [image_ids[i] for i in val_idx]

    model = build_r14_1(args.mode, fuse_mode=args.fuse_mode, l2_out=l2_out).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    logger.info("mode=%s params=%d device=%s", args.mode, n_params, device)

    # smoke: one real forward + loss
    if args.smoke:
        model.train()
        fb, zr, zn = next(iter(train_loader))
        fb, zr, zn = fb.to(device), zr.to(device), zn.to(device)
        pred, aux = model(fb)
        loss, parts = compute_loss(
            pred, zr, zn, args.loss, args.lambda_nce, args.temperature
        )
        loss.backward()
        opt.step()
        diag = local_token_diagnostics(aux["tokens0"], aux["f_prime"])
        logger.info(
            "SMOKE ok pred=%s loss=%.4f parts=%s diag=%s",
            tuple(pred.shape),
            float(loss),
            parts,
            diag,
        )
        blob = {
            "model": model.state_dict(),
            "mode": args.mode,
            "smoke": True,
            "n_params": n_params,
            "diag": diag,
            "loss_parts": parts,
        }
        torch.save(blob, os.path.join(args.out_dir, "model_smoke.pth"))
        print("SMOKE_OK", args.mode, args.out_dir)
        return

    best_cos = -1.0
    history = []
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        loss_sum, n = 0.0, 0
        for fb, zr, zn in tqdm.tqdm(train_loader, desc="{} ep{}".format(args.mode, epoch)):
            fb, zr, zn = fb.to(device), zr.to(device), zn.to(device)
            pred, aux = model(fb)
            loss, _ = compute_loss(
                pred, zr, zn, args.loss, args.lambda_nce, args.temperature
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * fb.shape[0]
            n += fb.shape[0]
        train_loss = loss_sum / max(n, 1)

        model.eval()
        with torch.no_grad():
            pred_v, aux_v = model(val_f.to(device))
            metrics = eval_metrics(
                pred_v.cpu(), val_raw, val_norm, val_subj, val_ids
            )
            diag = local_token_diagnostics(aux_v["tokens0"], aux_v["f_prime"])
            metrics.update(diag)
            if "alpha" in aux_v:
                metrics["alpha"] = aux_v["alpha"]

        row = {"epoch": epoch, "train_loss": train_loss, **metrics}
        history.append(row)
        logger.info(
            "epoch={} loss={:.4f} cos={:.4f} top1={:.4f} offdiag={:.4f} self_cos={:.4f}".format(
                epoch,
                train_loss,
                metrics["cos_mean"],
                metrics["top1"],
                metrics["local_offdiag_cos"],
                metrics["local_self_cos"],
            )
        )
        blob = {
            "model": model.state_dict(),
            "mode": args.mode,
            "epoch": epoch,
            "val_cos": metrics["cos_mean"],
            "metrics": metrics,
            "n_params": n_params,
            "target_pt": os.path.abspath(args.target_pt),
            "feature_dir": os.path.abspath(args.feature_dir),
            "seed": args.seed,
        }
        torch.save(blob, os.path.join(args.out_dir, "model_last.pth"))
        if metrics["cos_mean"] > best_cos:
            best_cos = metrics["cos_mean"]
            torch.save(blob, os.path.join(args.out_dir, "model_best_semantic.pth"))

    with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info(
        "DONE mode=%s best_cos=%.4f time=%.1fs",
        args.mode,
        best_cos,
        time.time() - t0,
    )
    print("DONE", args.out_dir)


if __name__ == "__main__":
    main()
