"""Train R8–R11 EEG→CLIP mappers (no diffusion prior, no SDXL).

Modes: r8_1|r8_2|r8_3|r9|r10_a|r10_b|r10_c|r11
Losses: cosine | mse | mse_infonce  (r8_1/2/3 fix the loss; r9+ take --loss)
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

from models.recon_temporal import build_recon_model, count_params  # noqa: E402
from recon_common import normalize_image_id, semantic_report_per_subject  # noqa: E402
from recon_train_prior import gather_split, ensure_split_manifest  # noqa: E402


MODE_TO_LOSS = {
    "r8_1": "cosine",
    "r8_2": "mse",
    "r8_3": "mse_infonce",
}


class PairDS(Dataset):
    def __init__(self, z_e, f_e, z_raw, z_norm, subjects=None, image_ids=None):
        self.z_e, self.f_e = z_e, f_e
        self.z_raw, self.z_norm = z_raw, z_norm
        self.subjects, self.image_ids = subjects, image_ids

    def __len__(self):
        return self.z_e.shape[0]

    def __getitem__(self, i):
        out = {
            "z_e": self.z_e[i],
            "f_e": self.f_e[i],
            "z_raw": self.z_raw[i],
            "z_norm": self.z_norm[i],
        }
        if self.subjects is not None:
            out["subject"] = int(self.subjects[i])
        if self.image_ids is not None:
            out["image_id"] = self.image_ids[i]
        return out


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_temporal")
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


def load_clip_targets(feature_dir, image_ids):
    """Return z_raw, z_norm stacks aligned to image_ids. Prefer raw.pt."""
    norm_path = os.path.join(feature_dir, "image_clip_vit_h.pt")
    raw_path = os.path.join(feature_dir, "image_clip_vit_h_raw.pt")
    norms_path = os.path.join(feature_dir, "image_clip_vit_h_raw_norms.pt")
    img_norm = torch.load(norm_path, weights_only=False)
    img_norm = {normalize_image_id(k): v for k, v in img_norm.items()}

    if os.path.isfile(raw_path):
        img_raw = torch.load(raw_path, weights_only=False)
        img_raw = {normalize_image_id(k): v for k, v in img_raw.items()}
        source = "raw.pt"
    elif os.path.isfile(norms_path):
        norms = torch.load(norms_path, weights_only=False)
        norms = {normalize_image_id(k): float(v) for k, v in norms.items()}
        img_raw = {k: img_norm[k] * norms[k] for k in img_norm if k in norms}
        source = "reconstructed_norm*raw_norm (exact, not *32)"
    else:
        raise FileNotFoundError(
            "Need image_clip_vit_h_raw.pt or image_clip_vit_h_raw_norms.pt. "
            "Run: python scripts/recon_cache_clip_raw.py"
        )

    zs_r, zs_n = [], []
    for k in image_ids:
        kid = normalize_image_id(k)
        if kid not in img_raw or kid not in img_norm:
            raise KeyError("missing CLIP for {}".format(kid))
        zs_r.append(img_raw[kid])
        zs_n.append(img_norm[kid])
    return torch.stack(zs_r, 0), torch.stack(zs_n, 0), source


def compute_loss(pred, z_raw, z_norm, loss_name: str, lambda_nce: float, temperature: float):
    parts = {}
    if loss_name == "cosine":
        p = F.normalize(pred, dim=-1)
        t = F.normalize(z_norm, dim=-1)
        loss = (1.0 - (p * t).sum(dim=-1)).mean()
        parts["L_cos"] = float(loss.detach())
        return loss, parts
    if loss_name == "mse":
        loss = F.mse_loss(pred, z_raw)
        parts["L_mse"] = float(loss.detach())
        return loss, parts
    if loss_name == "mse_infonce":
        l_mse = F.mse_loss(pred, z_raw)
        p = F.normalize(pred, dim=-1)
        t = F.normalize(z_norm, dim=-1)
        logits = p @ t.T / temperature
        labels = torch.arange(p.shape[0], device=p.device)
        l_nce = 0.5 * (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
        )
        loss = l_mse + lambda_nce * l_nce
        parts["L_mse"] = float(l_mse.detach())
        parts["L_nce"] = float(l_nce.detach())
        return loss, parts
    raise ValueError(loss_name)


def eval_metrics(pred, z_raw, z_norm, subjects, image_ids):
    pred_n = F.normalize(pred.float(), dim=-1)
    tgt_n = F.normalize(z_norm.float(), dim=-1)
    sem = semantic_report_per_subject(pred_n, tgt_n, subjects, image_ids, seed=0)
    mse = float(F.mse_loss(pred.float(), z_raw.float()))
    pn = float(pred.float().norm(dim=-1).mean())
    tn = float(z_raw.float().norm(dim=-1).mean())
    return {
        **{k: sem[k] for k in ("cos_mean", "two_way", "top1", "top5")},
        "mse": mse,
        "pred_norm_mean": pn,
        "target_norm_mean": tn,
        "norm_ratio": pn / max(tn, 1e-8),
        "n": sem["n"],
    }


def needs_f_e(mode: str) -> bool:
    return mode.lower() not in ("r8_1", "r8_2", "r8_3", "r8", "mlp")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        required=True,
        choices=[
            "r8_1", "r8_2", "r8_3", "r9",
            "r10_a", "r10_b", "r10_c", "r10_d", "r11",
        ],
    )
    p.add_argument(
        "--loss",
        default=None,
        choices=["cosine", "mse", "mse_infonce"],
        help="override; r8_1/2/3 ignore this and use fixed loss",
    )
    p.add_argument("--lambda_nce", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.07)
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
        help="optional R4.5 mlp_best_semantic.pth to init R8 MLP head",
    )
    args = p.parse_args()

    mode = args.mode.lower()
    loss_name = MODE_TO_LOSS.get(mode, args.loss or "mse_infonce")
    # cosine modes: L2 on head output helps; mse modes: no L2 on head
    l2_out = loss_name == "cosine"

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "recon_{}".format(mode), time.strftime("%Y-%m-%d-%H-%M")
    )
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger(out_dir)
    cfg = vars(args).copy()
    cfg["loss_resolved"] = loss_name
    cfg["l2_out"] = l2_out
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    eeg_train = torch.load(os.path.join(args.feature_dir, "eeg_train.pt"), weights_only=False)
    # gather_split needs img_emb for pairing — use norm dict keys
    img_norm = torch.load(
        os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False
    )
    img_norm = {normalize_image_id(k): v for k, v in img_norm.items()}
    z_e, f_e, _z_i_dummy, image_ids, concepts, subjects = gather_split(eeg_train, img_norm)
    z_raw, z_norm, clip_src = load_clip_targets(args.feature_dir, image_ids)
    logger.info("CLIP targets source=%s raw_norm≈%.4f", clip_src, float(z_raw.norm(dim=-1).mean()))

    man = ensure_split_manifest(
        args.split_manifest, image_ids, concepts, subjects.tolist(),
        args.val_ratio, args.seed, args.group_by, logger,
    )
    with open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    tr_idx, val_idx = man["train_indices"], man["val_indices"]

    train_loader = DataLoader(
        PairDS(
            z_e[tr_idx], f_e[tr_idx], z_raw[tr_idx], z_norm[tr_idx],
            subjects[tr_idx], [image_ids[i] for i in tr_idx],
        ),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_pack = {
        "z_e": z_e[val_idx],
        "f_e": f_e[val_idx],
        "z_raw": z_raw[val_idx],
        "z_norm": z_norm[val_idx],
        "subjects": subjects[val_idx].tolist(),
        "image_ids": [image_ids[i] for i in val_idx],
    }

    model = build_recon_model(mode, l2_out=l2_out).to(device)
    if args.init_mlp_ckpt and mode.startswith("r8"):
        from models.recon_mlp import extract_mlp_head_state_dict
        blob = torch.load(args.init_mlp_ckpt, map_location="cpu", weights_only=False)
        head_sd = extract_mlp_head_state_dict(blob)
        # extract returns net.*; MLPFromZE.net expects layer keys without prefix
        stripped = {
            (k[4:] if k.startswith("net.") else k): v for k, v in head_sd.items()
        }
        model.net.load_state_dict(stripped, strict=True)
        logger.info("init R8 MLP from %s", args.init_mlp_ckpt)

    n_params = count_params(model)
    logger.info("mode=%s loss=%s params=%d", mode, loss_name, n_params)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_cos = -1.0
    history = []
    t0 = time.time()
    peak_mem = 0.0

    for epoch in range(args.epochs):
        model.train()
        loss_sum, n = 0.0, 0
        part_acc = {}
        for batch in tqdm.tqdm(train_loader, desc="{} ep{}".format(mode, epoch)):
            z_b = batch["z_e"].to(device)
            f_b = batch["f_e"].to(device)
            if needs_f_e(mode):
                pred, aux = model(f_b)
            else:
                pred, aux = model(z_b, f_b)
            zr = batch["z_raw"].to(device)
            zn = batch["z_norm"].to(device)
            loss, parts = compute_loss(
                pred, zr, zn, loss_name, args.lambda_nce, args.temperature
            )
            # R10-D: also align local aggregate → same CLIP head (for dual IP inject)
            if mode in ("r10_d", "r10d") and aux.get("f_prime") is not None:
                z_l = model.fuse.agg(aux["f_prime"])
                pred_l = model.fuse.head(z_l)
                loss_l, parts_l = compute_loss(
                    pred_l, zr, zn, loss_name, args.lambda_nce, args.temperature
                )
                loss = loss + 0.5 * loss_l
                parts["L_local"] = float(loss_l.detach())
                for k, v in parts_l.items():
                    parts["local_" + k] = v
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * pred.shape[0]
            n += pred.shape[0]
            for k, v in parts.items():
                part_acc[k] = part_acc.get(k, 0.0) + v * pred.shape[0]
        train_loss = loss_sum / max(n, 1)
        train_parts = {k: v / max(n, 1) for k, v in part_acc.items()}

        model.eval()
        with torch.no_grad():
            if needs_f_e(mode):
                pred_v, aux_v = model(val_pack["f_e"].to(device))
            else:
                pred_v, aux_v = model(val_pack["z_e"].to(device), val_pack["f_e"].to(device))
            pred_v = pred_v.cpu()
            metrics = eval_metrics(
                pred_v, val_pack["z_raw"], val_pack["z_norm"],
                val_pack["subjects"], val_pack["image_ids"],
            )
        if torch.cuda.is_available():
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 1e9)

        gamma = None
        if hasattr(model, "fuse") and hasattr(model.fuse, "gamma"):
            gamma = float(model.fuse.gamma.detach().cpu())
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **train_parts,
            **metrics,
            "gamma": gamma,
        }
        history.append(row)
        logger.info(
            "epoch={} loss={:.4f} cos={:.4f} mse={:.4f} nr={:.3f} 2way={:.4f} "
            "top1={:.4f} top5={:.4f}{}".format(
                epoch, train_loss, metrics["cos_mean"], metrics["mse"],
                metrics["norm_ratio"], metrics["two_way"], metrics["top1"], metrics["top5"],
                " gamma={:.4f}".format(gamma) if gamma is not None else "",
            )
        )

        blob = {
            "model": model.state_dict(),
            "mode": mode,
            "loss": loss_name,
            "lambda_nce": args.lambda_nce,
            "temperature": args.temperature,
            "l2_out": l2_out,
            "epoch": epoch,
            "val_cos": metrics["cos_mean"],
            "metrics": metrics,
            "n_params": n_params,
            "seed": args.seed,
            "feature_dir": os.path.abspath(args.feature_dir),
            "split_manifest": os.path.abspath(args.split_manifest),
            "clip_target_source": clip_src,
        }
        torch.save(blob, os.path.join(out_dir, "model_last.pth"))
        if metrics["cos_mean"] > best_cos:
            best_cos = metrics["cos_mean"]
            torch.save(blob, os.path.join(out_dir, "model_best_semantic.pth"))
            # alias for SDXL scripts expecting mlp/prior names
            torch.save(blob, os.path.join(out_dir, "mlp_best_semantic.pth"))
            torch.save(
                {
                    "keys": val_pack["image_ids"],
                    "subjects": val_pack["subjects"],
                    "pred": pred_v,
                    "z_raw": val_pack["z_raw"],
                    "z_norm": val_pack["z_norm"],
                },
                os.path.join(out_dir, "val_pred_best.pt"),
            )
            logger.info("saved model_best_semantic.pth val_cos={:.4f}".format(best_cos))

    elapsed = time.time() - t0
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    summary = {
        "mode": mode,
        "loss": loss_name,
        "best_val_cos": best_cos,
        "n_params": n_params,
        "train_seconds": elapsed,
        "peak_mem_gb": peak_mem,
    }
    with open(os.path.join(out_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(
        "DONE mode=%s best_cos=%.4f params=%d time=%.1fs peak_mem=%.2fGB -> %s",
        mode, best_cos, n_params, elapsed, peak_mem, out_dir,
    )
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
