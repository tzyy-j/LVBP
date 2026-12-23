"""R7 post-mortem diagnostics (feature-level, no SDXL).

D1  Sample R7 prior → pred/target L2 norms + val_cos / 2way / top1
D2  Same R7 with force_gamma_zero=True (temporal branch off at inference)
D3  R1 prior under same scale/clip/sample protocol vs R7

Defaults point at Exp-R567 R7 and Exp-R4 R4.1 (both scale=1, clip_sample=1).

Usage:
  python scripts/recon_diagnose_r7.py \\
    --r7_ckpt logs/recon_exp_r567/2026-12-23-03-40/R7/prior_best_semantic.pth \\
    --r1_ckpt logs/recon_exp4/2026-12-17-10-23/R4.1/prior_best_semantic.pth
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from recon_common import normalize_image_id, semantic_report_per_subject
from recon_diagnose_prior import (  # noqa: E402
    batch_sample,
    gather_test,
    load_prior,
    parse_subjects,
    scheduler_from_meta,
)


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_diagnose_r7")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    fh = logging.FileHandler(os.path.join(path, "diagnose.log"), encoding="utf-8")
    sh = logging.StreamHandler()
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _hist_norm_peek(ckpt_dir: str) -> dict:
    """Pull last pred_norm_mean / target_norm_mean from training history if present."""
    hp = os.path.join(ckpt_dir, "history.json")
    if not os.path.isfile(hp):
        return {}
    hist = json.load(open(hp, encoding="utf-8"))
    rows = [h for h in hist if h.get("pred_norm_mean") is not None]
    if not rows:
        return {"note": "history has no pred_norm_mean (not logged)"}
    last = rows[-1]
    best = max(
        (h for h in hist if h.get("val_cos") is not None),
        key=lambda h: h["val_cos"],
        default=None,
    )
    out = {
        "last_epoch_with_norm": last.get("epoch"),
        "last_pred_norm_mean": last.get("pred_norm_mean"),
        "last_target_norm_mean": last.get("target_norm_mean"),
        "last_val_cos": last.get("val_cos"),
    }
    if best is not None:
        out["best_val_cos_epoch"] = best.get("epoch")
        out["best_val_cos"] = best.get("val_cos")
        out["best_pred_norm_mean"] = best.get("pred_norm_mean")
        out["best_target_norm_mean"] = best.get("target_norm_mean")
    return out


def _pack_sem(name, h, z_i, subs, keys, meta, extra=None):
    sem = semantic_report_per_subject(h, z_i, subs, keys, seed=0)
    row = {
        "name": name,
        "ckpt": meta.get("ckpt"),
        "mode": meta.get("mode"),
        "scale": meta.get("image_embed_scale"),
        "clip_sample": meta.get("clip_sample"),
        "gamma_ckpt": meta.get("gamma"),
        "val_cos_ckpt": meta.get("val_cos"),
        "cos_mean": sem["cos_mean"],
        "two_way": sem["two_way"],
        "top1": sem["top1"],
        "top5": sem["top5"],
        "pred_norm_mean": sem["pred_norm_mean"],
        "target_norm_mean": sem["target_norm_mean"],
        "n": sem["n"],
    }
    if extra:
        row.update(extra)
    return row, sem


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--r7_ckpt",
        default=os.path.join(
            ROOT, "logs", "recon_exp_r567", "2026-12-23-03-40", "R7",
            "prior_best_semantic.pth",
        ),
    )
    p.add_argument(
        "--r1_ckpt",
        default=os.path.join(
            ROOT, "logs", "recon_exp4", "2026-12-17-10-23", "R4.1",
            "prior_best_semantic.pth",
        ),
        help="Same protocol prior (prefer R4.1: scale=1 clip_sample=1)",
    )
    p.add_argument(
        "--feature_dir",
        default=os.path.join(ROOT, "logs", "recon_cache", "features"),
    )
    p.add_argument("--out_dir", default=None)
    p.add_argument("--subjects", default="1-10")
    p.add_argument("--max_images", type=int, default=0, help="0=all; e.g. 20 for smoke")
    p.add_argument("--prior_steps", type=int, default=50)
    p.add_argument("--prior_guidance", type=float, default=2.0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--skip",
        default="",
        help="comma list: d1,d2,d3",
    )
    args = p.parse_args()
    skip = {x.strip().lower() for x in args.skip.split(",") if x.strip()}

    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "recon_diagnose_r7", time.strftime("%Y-%m-%d-%H-%M")
    )
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subjects = parse_subjects(args.subjects)

    eeg_test = torch.load(
        os.path.join(args.feature_dir, "eeg_test.pt"), weights_only=False
    )
    img_emb = torch.load(
        os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False
    )
    img_emb = {normalize_image_id(k): v for k, v in img_emb.items()}
    z_e, f_e, z_i, keys, subs = gather_test(
        eeg_test, img_emb, subjects, max_images=args.max_images
    )
    logger.info(
        "test N=%d z_e=%s target_norm≈%.4f",
        z_e.shape[0], tuple(z_e.shape), float(z_i.norm(dim=-1).mean()),
    )

    report = {
        "n": z_e.shape[0],
        "subjects": subjects,
        "seed": args.seed,
        "prior_steps": args.prior_steps,
        "prior_guidance": args.prior_guidance,
    }

    # ---- load R7 ----
    if not os.path.isfile(args.r7_ckpt):
        raise FileNotFoundError("r7_ckpt not found: {}".format(args.r7_ckpt))
    model_r7, meta_r7 = load_prior(args.r7_ckpt, device)
    scale_r7 = float(meta_r7.get("image_embed_scale", 1.0))
    sched_r7 = scheduler_from_meta(meta_r7)
    logger.info(
        "R7 ckpt mode=%s scale=%s clip_sample=%s gamma=%s val_cos_ckpt=%s",
        meta_r7.get("mode"), scale_r7, meta_r7.get("clip_sample"),
        meta_r7.get("gamma"), meta_r7.get("val_cos"),
    )
    report["r7_meta"] = {k: meta_r7.get(k) for k in (
        "ckpt", "mode", "image_embed_scale", "clip_sample", "gamma",
        "val_cos", "val_mse", "epoch", "prediction_type",
    )}
    report["r7_history_norm_peek"] = _hist_norm_peek(os.path.dirname(args.r7_ckpt))
    logger.info("R7 history norm peek: %s", json.dumps(report["r7_history_norm_peek"]))

    h_r7 = None
    if "d1" not in skip:
        logger.info("=== D1 R7 sample → norms + semantics ===")
        h_r7 = batch_sample(
            model_r7, z_e, f_e, sched_r7, args.batch_size,
            args.prior_steps, args.prior_guidance, args.seed, device,
            image_embed_scale=scale_r7, subjects=subs, desc="d1_r7",
        )
        torch.save({"h": h_r7, "keys": keys, "subjects": subs},
                   os.path.join(out_dir, "pred_r7.pt"))
        row, sem = _pack_sem("D1_r7", h_r7, z_i, subs, keys, meta_r7)
        report["d1"] = row
        report["d1_full"] = sem
        logger.info(
            "D1 cos=%.4f 2way=%.4f top1=%.4f pred_norm=%.4f target_norm=%.4f "
            "(||eps||~sqrt(1024)≈32 if unnormalized)",
            row["cos_mean"], row["two_way"], row["top1"],
            row["pred_norm_mean"], row["target_norm_mean"],
        )

    if "d2" not in skip:
        logger.info("=== D2 R7 force_gamma_zero ===")
        h_g0 = batch_sample(
            model_r7, z_e, f_e, sched_r7, args.batch_size,
            args.prior_steps, args.prior_guidance, args.seed, device,
            image_embed_scale=scale_r7, force_gamma_zero=True,
            subjects=subs, desc="d2_r7_gamma0",
        )
        torch.save({"h": h_g0, "keys": keys, "subjects": subs},
                   os.path.join(out_dir, "pred_r7_gamma0.pt"))
        extra = {}
        if h_r7 is not None:
            p = torch.nn.functional.normalize(h_r7.float(), dim=-1)
            q = torch.nn.functional.normalize(h_g0.float(), dim=-1)
            extra["cos(r7, r7_gamma0)"] = float((p * q).sum(dim=-1).mean())
            extra["||r7 - r7_gamma0||_mean"] = float((h_r7 - h_g0).norm(dim=-1).mean())
        row, sem = _pack_sem(
            "D2_r7_gamma0", h_g0, z_i, subs, keys, meta_r7, extra=extra
        )
        report["d2"] = row
        report["d2_full"] = sem
        logger.info(
            "D2 cos=%.4f 2way=%.4f top1=%.4f pred_norm=%.4f cos(r7,g0)=%s",
            row["cos_mean"], row["two_way"], row["top1"], row["pred_norm_mean"],
            extra.get("cos(r7, r7_gamma0)"),
        )
        if h_r7 is None and "d1" not in skip:
            pass
        elif h_r7 is not None:
            delta = row["cos_mean"] - report["d1"]["cos_mean"]
            logger.info(
                "D2−D1 Δcos=%.4f  (≈0 ⇒ temporal branch unused at inference)",
                delta,
            )

    del model_r7
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if "d3" not in skip:
        if not os.path.isfile(args.r1_ckpt):
            raise FileNotFoundError(
                "r1_ckpt not found: {} (set R1_CKPT to R4.1 prior)".format(args.r1_ckpt)
            )
        logger.info("=== D3 R1 same-protocol vs R7 ===")
        model_r1, meta_r1 = load_prior(args.r1_ckpt, device)
        scale_r1 = float(meta_r1.get("image_embed_scale", 1.0))
        sched_r1 = scheduler_from_meta(meta_r1)
        logger.info(
            "R1 ckpt mode=%s scale=%s clip_sample=%s val_cos_ckpt=%s",
            meta_r1.get("mode"), scale_r1, meta_r1.get("clip_sample"),
            meta_r1.get("val_cos"),
        )
        if abs(scale_r1 - scale_r7) > 1e-6 or bool(meta_r1.get("clip_sample")) != bool(
            meta_r7.get("clip_sample")
        ):
            logger.warning(
                "PROTOCOL MISMATCH R1(scale=%s clip=%s) vs R7(scale=%s clip=%s) "
                "— prefer R4.1 for fair D3",
                scale_r1, meta_r1.get("clip_sample"), scale_r7, meta_r7.get("clip_sample"),
            )
        h_r1 = batch_sample(
            model_r1, z_e, f_e, sched_r1, args.batch_size,
            args.prior_steps, args.prior_guidance, args.seed, device,
            image_embed_scale=scale_r1, subjects=subs, desc="d3_r1",
        )
        torch.save({"h": h_r1, "keys": keys, "subjects": subs},
                   os.path.join(out_dir, "pred_r1.pt"))
        row, sem = _pack_sem("D3_r1", h_r1, z_i, subs, keys, meta_r1)
        report["d3"] = row
        report["d3_full"] = sem
        report["r1_meta"] = {k: meta_r1.get(k) for k in (
            "ckpt", "mode", "image_embed_scale", "clip_sample", "gamma",
            "val_cos", "val_mse", "epoch",
        )}
        logger.info(
            "D3 cos=%.4f 2way=%.4f top1=%.4f pred_norm=%.4f target_norm=%.4f",
            row["cos_mean"], row["two_way"], row["top1"],
            row["pred_norm_mean"], row["target_norm_mean"],
        )
        if "d1" in report:
            logger.info(
                "D3−D1 Δcos=%.4f  (R1−R7; ≈0 ⇒ bottleneck is prior not temporal)",
                row["cos_mean"] - report["d1"]["cos_mean"],
            )
        del model_r1

    # ---- summary table ----
    lines = [
        "",
        "================ R7 diagnose summary ================",
        "{:<16} {:>8} {:>6} {:>6} {:>10} {:>10}".format(
            "exp", "cos", "2way", "top1", "pred_norm", "tgt_norm"
        ),
    ]
    for key in ("d1", "d2", "d3"):
        if key not in report:
            continue
        r = report[key]
        lines.append(
            "{:<16} {:>8.4f} {:>6.3f} {:>6.3f} {:>10.4f} {:>10.4f}".format(
                r["name"], r["cos_mean"], r["two_way"], r["top1"],
                r["pred_norm_mean"], r["target_norm_mean"],
            )
        )
    lines.append("==================================================")
    lines.append(
        "Read: pred_norm≈1 like target ⇒ scale OK; "
        "D2≈D1 ⇒ gamma unused; D3≈D1 low ⇒ prior itself broken."
    )
    summary = "\n".join(lines)
    logger.info(summary)
    with open(os.path.join(out_dir, "SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
        f.write(json.dumps({k: report.get(k) for k in ("d1", "d2", "d3", "r7_meta", "r1_meta")},
                           indent=2, default=str))
        f.write("\n")

    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("DONE -> %s", out_dir)
    print("DONE", out_dir)
    print(summary)


if __name__ == "__main__":
    main()
