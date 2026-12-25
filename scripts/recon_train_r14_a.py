"""Train R14-A-G: TemporalFilterEncoder on raw EEG → fused RN50.

Independent of R14-1 / R13 SDXL. Checkpoints under logs/recon_exp_r14_a/.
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

from models.recon_r14 import R14AG_Model  # noqa: E402
from recon_cache_features import load_eeg_split  # noqa: E402
from recon_common import concept_from_image_id, normalize_image_id  # noqa: E402
from recon_train_prior import ensure_split_manifest  # noqa: E402
from recon_train_temporal import compute_loss, eval_metrics  # noqa: E402


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("r14_a")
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


def gather_raw_eeg(data_path, subjects, target_pt):
    blob = torch.load(target_pt, weights_only=False, map_location="cpu")
    fused = {
        normalize_image_id(k): v.float()
        for k, v in blob.items()
        if torch.is_tensor(v)
    }
    xs, zs, ids, concepts, subs = [], [], [], [], []
    miss = 0
    for sub in subjects:
        eeg, keys = load_eeg_split(data_path, int(sub), "train")
        for i, k in enumerate(keys):
            kid = normalize_image_id(k)
            if kid not in fused:
                miss += 1
                continue
            xs.append(eeg[i])
            zs.append(fused[kid])
            ids.append(kid)
            concepts.append(concept_from_image_id(kid))
            subs.append(int(sub))
    if miss:
        print("warning: missing fused targets:", miss)
    x = torch.stack(xs, 0)
    z = torch.stack(zs, 0)
    z_norm = F.normalize(z, dim=-1)
    return x, z, z_norm, ids, concepts, torch.tensor(subs, dtype=torch.long)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="r14_a_g", choices=["r14_a_g"])
    p.add_argument(
        "--data_path",
        default=os.path.join(os.path.dirname(ROOT), "data", "things-eeg"),
    )
    p.add_argument(
        "--target_pt",
        default=os.path.join(ROOT, "logs", "r14_cache", "image_fused_rn50.pt"),
    )
    p.add_argument(
        "--split_manifest",
        default=os.path.join(ROOT, "logs", "r14_cache", "split_manifest_r14_a.json"),
    )
    p.add_argument("--subjects", default="1-10", help="e.g. 1-10 or 1,2,3")
    p.add_argument("--n_temporal", type=int, default=6)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument(
        "--loss",
        default="mse_infonce",
        choices=["cosine", "mse", "mse_infonce"],
    )
    p.add_argument("--lambda_nce", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if "-" in args.subjects and "," not in args.subjects:
        a, b = args.subjects.split("-", 1)
        subjects = list(range(int(a), int(b) + 1))
    else:
        subjects = [int(x) for x in args.subjects.split(",") if x.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = create_logger(args.out_dir)
    l2_out = args.loss == "cosine"
    cfg = vars(args).copy()
    cfg["subjects_resolved"] = subjects
    cfg["l2_out"] = l2_out
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    x, z_raw, z_norm, image_ids, concepts, subjects_t = gather_raw_eeg(
        args.data_path, subjects, args.target_pt
    )
    logger.info(
        "n=%d x=%s z=%s subjects=%s",
        len(image_ids),
        tuple(x.shape),
        tuple(z_raw.shape),
        subjects,
    )

    man = ensure_split_manifest(
        args.split_manifest,
        image_ids,
        concepts,
        subjects_t.tolist(),
        0.05,
        args.seed,
        "concept",
        logger,
    )
    with open(os.path.join(args.out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    train_idx, val_idx = man["train_indices"], man["val_indices"]

    if args.smoke:
        train_idx = train_idx[: min(128, len(train_idx))]
        val_idx = val_idx[: min(64, len(val_idx))]
        args.epochs = 1
        args.batch_size = min(32, len(train_idx))

    train_loader = DataLoader(
        TensorDataset(x[train_idx], z_raw[train_idx], z_norm[train_idx]),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=not args.smoke,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_x = x[val_idx]
    val_raw = z_raw[val_idx]
    val_norm = z_norm[val_idx]
    val_subj = subjects_t[val_idx].tolist()
    val_ids = [image_ids[i] for i in val_idx]

    model = R14AG_Model(n_temporal=args.n_temporal, l2_out=l2_out).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    logger.info("mode=%s params=%d n_temp=%d device=%s", args.mode, n_params, args.n_temporal, device)

    if args.smoke:
        model.train()
        xb, zr, zn = next(iter(train_loader))
        xb, zr, zn = xb.to(device), zr.to(device), zn.to(device)
        pred, aux = model(xb)
        loss, parts = compute_loss(
            pred, zr, zn, args.loss, args.lambda_nce, args.temperature
        )
        loss.backward()
        opt.step()
        logger.info(
            "SMOKE ok pred=%s f_t=%s loss=%.4f parts=%s",
            tuple(pred.shape),
            tuple(aux["f_t"].shape),
            float(loss),
            parts,
        )
        torch.save(
            {
                "model": model.state_dict(),
                "mode": args.mode,
                "smoke": True,
                "n_params": n_params,
                "loss_parts": parts,
            },
            os.path.join(args.out_dir, "model_smoke.pth"),
        )
        print("SMOKE_OK", args.mode, args.out_dir)
        return

    best_cos = -1.0
    history = []
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        loss_sum, n = 0.0, 0
        for xb, zr, zn in tqdm.tqdm(train_loader, desc="r14_a_g ep{}".format(epoch)):
            xb, zr, zn = xb.to(device), zr.to(device), zn.to(device)
            pred, _ = model(xb)
            loss, _ = compute_loss(
                pred, zr, zn, args.loss, args.lambda_nce, args.temperature
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * xb.shape[0]
            n += xb.shape[0]
        train_loss = loss_sum / max(n, 1)

        model.eval()
        with torch.no_grad():
            pred_v, aux_v = model(val_x.to(device))
            metrics = eval_metrics(
                pred_v.cpu(), val_raw, val_norm, val_subj, val_ids
            )
            # retain F_T diversity diagnostic
            ft = F.normalize(aux_v["f_t"].float(), dim=-1)
            sim = torch.einsum("bnd,bmd->bnm", ft, ft)
            off = []
            nt = ft.shape[1]
            for i in range(nt):
                for j in range(i + 1, nt):
                    off.append(sim[:, i, j].mean())
            metrics["ft_offdiag_cos"] = float(torch.stack(off).mean().cpu()) if off else 0.0

        row = {"epoch": epoch, "train_loss": train_loss, **metrics}
        history.append(row)
        logger.info(
            "epoch={} loss={:.4f} cos={:.4f} top1={:.4f} ft_offdiag={:.4f}".format(
                epoch,
                train_loss,
                metrics["cos_mean"],
                metrics["top1"],
                metrics["ft_offdiag_cos"],
            )
        )
        blob = {
            "model": model.state_dict(),
            "mode": args.mode,
            "epoch": epoch,
            "val_cos": metrics["cos_mean"],
            "metrics": metrics,
            "n_params": n_params,
            "n_temporal": args.n_temporal,
            "target_pt": os.path.abspath(args.target_pt),
            "seed": args.seed,
        }
        torch.save(blob, os.path.join(args.out_dir, "model_last.pth"))
        if metrics["cos_mean"] > best_cos:
            best_cos = metrics["cos_mean"]
            torch.save(blob, os.path.join(args.out_dir, "model_best_semantic.pth"))

    with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info("DONE best_cos=%.4f time=%.1fs", best_cos, time.time() - t0)
    print("DONE", args.out_dir)


if __name__ == "__main__":
    main()
