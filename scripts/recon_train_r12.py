"""Train / export R12.1–R12.4 feature-level EEG→CLIP conditions (no SDXL).

R12.1: load R8.2 Global Head; eval-only export (or optional fine-tune off by default).
R12.2–R12.4: freeze Global Head + R10 local backbone; train DynamicCond with MSE (R8.2).

Z_E from Stage1 cache [B,1024]; F'_E from R10 encode (not R10 CLS as global).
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

from models.recon_dynamic_cond import (  # noqa: E402
    DEFAULT_TURBO_TIMESTEPS,
    build_r12_model,
    normalize_r12_mode,
)
from recon_common import normalize_image_id  # noqa: E402
from recon_train_prior import ensure_split_manifest, gather_split  # noqa: E402
from recon_train_temporal import (  # noqa: E402
    compute_loss,
    eval_metrics,
    load_clip_targets,
)


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_r12")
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


def sample_train_t(batch_size, device, timesteps=DEFAULT_TURBO_TIMESTEPS):
    idx = torch.randint(0, len(timesteps), (batch_size,), device=device)
    table = torch.tensor(timesteps, device=device, dtype=torch.long)
    return table[idx]


@torch.no_grad()
def eval_over_timesteps(model, val_pack, device, timesteps, loss_name="mse"):
    """Mean metrics over fixed Turbo timesteps (R12.3/4a)."""
    z = val_pack["z_e"].to(device)
    f = val_pack["f_e"].to(device)
    rows = []
    preds = []
    for t_val in timesteps:
        t = torch.full((z.shape[0],), int(t_val), device=device, dtype=torch.long)
        h_t, aux = model(z, f, t=t)
        preds.append(h_t.cpu())
        rows.append(
            {
                "t": int(t_val),
                "gamma_mean": float(aux["gamma"].float().mean().cpu())
                if aux.get("gamma") is not None
                else 0.0,
                "attn": aux["attn"].float().mean(0).cpu().tolist()
                if aux.get("attn") is not None
                else None,
                "res_ratio": float(
                    (aux["residual_norm"] / aux["h_g_norm"].clamp_min(1e-6))
                    .mean()
                    .cpu()
                )
                if aux.get("residual_norm") is not None
                else 0.0,
                "cos_ht_hg": float(
                    F.cosine_similarity(h_t, aux["h_g"], dim=-1).mean().cpu()
                ),
            }
        )
    # report metrics on mean pred across t (and on t0)
    pred_mean = torch.stack(preds, 0).mean(0)
    metrics = eval_metrics(
        pred_mean,
        val_pack["z_raw"],
        val_pack["z_norm"],
        val_pack["subjects"],
        val_pack["image_ids"],
    )
    # pairwise cos between step embeds
    step_sims = []
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            step_sims.append(
                float(F.cosine_similarity(preds[i], preds[j], dim=-1).mean())
            )
    metrics["step_cos_mean"] = float(sum(step_sims) / max(len(step_sims), 1))
    metrics["per_t"] = rows
    # also metrics at first / last t
    metrics["cos_t0"] = float(
        F.cosine_similarity(
            F.normalize(preds[0], dim=-1),
            F.normalize(val_pack["z_norm"], dim=-1),
            dim=-1,
        ).mean()
    )
    metrics["cos_t_last"] = float(
        F.cosine_similarity(
            F.normalize(preds[-1], dim=-1),
            F.normalize(val_pack["z_norm"], dim=-1),
            dim=-1,
        ).mean()
    )
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        required=True,
        choices=["r12_1", "r12_2", "r12_3", "r12_4a", "r12_4b"],
    )
    p.add_argument("--feature_dir", default=os.path.join(ROOT, "logs", "recon_cache", "features"))
    p.add_argument(
        "--split_manifest",
        default=os.path.join(ROOT, "logs", "recon_cache", "split_manifest.json"),
    )
    p.add_argument(
        "--r8_ckpt",
        default=os.path.join(
            ROOT, "logs", "recon_exp_r8_r11", "2026-12-24-03-37", "R8.2", "model_best_semantic.pth"
        ),
    )
    p.add_argument(
        "--r10_ckpt",
        default=os.path.join(
            ROOT, "logs", "recon_exp_r8_r11", "2026-12-24-03-37", "R10-A", "model_best_semantic.pth"
        ),
        help="R10 local backbone for F'_E (R10-A/D same encoder)",
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--gamma_init", type=float, default=0.01)
    p.add_argument("--unfreeze_global", action="store_true")
    p.add_argument("--unfreeze_local", action="store_true")
    p.add_argument(
        "--clone_from",
        default="",
        help="For r12_4a: copy R12.3 weights then force γ=0 at eval/gen (no retrain)",
    )
    args = p.parse_args()

    mode = normalize_r12_mode(args.mode)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "mode": mode, "timesteps": list(DEFAULT_TURBO_TIMESTEPS)}, f, indent=2)

    eeg_train = torch.load(os.path.join(args.feature_dir, "eeg_train.pt"), weights_only=False)
    img_norm = torch.load(os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False)
    img_norm = {normalize_image_id(k): v for k, v in img_norm.items()}
    z_e, f_e, _zi, image_ids, concepts, subjects = gather_split(eeg_train, img_norm)
    z_raw, z_norm, clip_src = load_clip_targets(args.feature_dir, image_ids)
    logger.info("clip_target_source=%s n=%d", clip_src, len(image_ids))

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
    with open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    train_idx, val_idx = man["train_indices"], man["val_indices"]

    train_ds = TensorDataset(
        z_e[train_idx],
        f_e[train_idx],
        z_raw[train_idx],
        z_norm[train_idx],
    )
    train_loader = DataLoader(
        train_ds,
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

    model = build_r12_model(
        mode,
        gamma_init=args.gamma_init,
        freeze_global=not args.unfreeze_global,
        freeze_local_encoder=not args.unfreeze_local,
    ).to(device)
    if not os.path.isfile(args.r8_ckpt):
        raise FileNotFoundError("R8.2 ckpt missing: {}".format(args.r8_ckpt))
    cloned = False
    if args.clone_from:
        if mode != "r12_4a":
            raise ValueError("--clone_from is only for r12_4a (γ=0 ablation of R12.3)")
        if not os.path.isfile(args.clone_from):
            raise FileNotFoundError(args.clone_from)
        src = torch.load(args.clone_from, map_location="cpu", weights_only=False)
        model.load_state_dict(src["model"], strict=True)
        cloned = True
        logger.info("cloned R12.3 weights from %s → r12_4a (force γ=0)", args.clone_from)
    else:
        model.load_global_from_r8(args.r8_ckpt)
        logger.info("loaded Global Head from %s", args.r8_ckpt)
        if mode != "r12_1":
            if not os.path.isfile(args.r10_ckpt):
                raise FileNotFoundError("R10 ckpt missing: {}".format(args.r10_ckpt))
            model.load_local_from_r10(args.r10_ckpt)
            logger.info("loaded R10 local backbone from %s", args.r10_ckpt)

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.trainable_parameters())
    logger.info("mode=%s params=%d trainable=%d", mode, n_params, n_train)

    # R12.1 export-only; R12.4a clone-only (do not train with γ≡0 — no residual grad)
    if mode == "r12_4a" and not cloned:
        raise RuntimeError(
            "r12_4a must use --clone_from <R12.3 model_best_semantic.pth> "
            "(ablation = same weights, γ forced to 0)"
        )
    if mode == "r12_1" or cloned or n_train == 0:
        model.eval()
        with torch.no_grad():
            if mode in ("r12_4a",) or cloned:
                metrics = eval_over_timesteps(
                    model, val_pack, device, DEFAULT_TURBO_TIMESTEPS
                )
                # strip non-json per_t later; keep scalar metrics
                per_t = metrics.pop("per_t", None)
            else:
                h, _ = model(val_pack["z_e"].to(device), val_pack["f_e"].to(device))
                metrics = eval_metrics(
                    h.cpu(),
                    val_pack["z_raw"],
                    val_pack["z_norm"],
                    val_pack["subjects"],
                    val_pack["image_ids"],
                )
                per_t = None
        blob = {
            "model": model.state_dict(),
            "mode": mode,
            "loss": "mse",
            "l2_out": False,
            "val_cos": metrics["cos_mean"],
            "metrics": {k: v for k, v in metrics.items() if k != "per_t"},
            "per_t": per_t,
            "n_params": n_params,
            "n_trainable": 0 if cloned or mode == "r12_1" else n_train,
            "r8_ckpt": os.path.abspath(args.r8_ckpt),
            "r10_ckpt": os.path.abspath(args.r10_ckpt),
            "clone_from": os.path.abspath(args.clone_from) if args.clone_from else None,
            "feature_dir": os.path.abspath(args.feature_dir),
            "split_manifest": os.path.abspath(args.split_manifest),
            "clip_target_source": clip_src,
            "timesteps": list(DEFAULT_TURBO_TIMESTEPS),
            "seed": args.seed,
        }
        torch.save(blob, os.path.join(out_dir, "model_best_semantic.pth"))
        torch.save(blob, os.path.join(out_dir, "model_last.pth"))
        hist_row = {"epoch": 0, **{k: v for k, v in metrics.items() if k != "per_t"}}
        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump([hist_row], f, indent=2)
        if per_t is not None:
            with open(os.path.join(out_dir, "diag_best.json"), "w", encoding="utf-8") as f:
                json.dump({"per_t": per_t, "metrics": hist_row}, f, indent=2)
        logger.info(
            "DONE mode=%s best_cos=%.4f params=%d (export/clone-only)",
            mode,
            metrics["cos_mean"],
            n_params,
        )
        print("DONE", out_dir)
        return

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr)
    best_cos = -1.0
    history = []
    t0 = time.time()
    loss_name = "mse"
    timesteps = DEFAULT_TURBO_TIMESTEPS

    for epoch in range(args.epochs):
        model.train()
        # keep frozen modules in eval for BN/Dropout stability (none here, but OK)
        model.global_head.eval()
        model.local_backbone.eval()
        loss_sum, n = 0.0, 0
        for batch in tqdm.tqdm(train_loader, desc="{} ep{}".format(mode, epoch)):
            z_b, f_b, zr, zn = [x.to(device) for x in batch]
            if mode == "r12_3":
                t_b = sample_train_t(z_b.shape[0], device, timesteps)
            else:
                t_b = None
            h_t, aux = model(z_b, f_b, t=t_b)
            loss, parts = compute_loss(h_t, zr, zn, loss_name, 0.5, 0.07)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * z_b.shape[0]
            n += z_b.shape[0]
        train_loss = loss_sum / max(n, 1)

        model.eval()
        with torch.no_grad():
            if mode == "r12_3":
                metrics = eval_over_timesteps(
                    model, val_pack, device, timesteps, loss_name
                )
            else:
                h_v, aux_v = model(
                    val_pack["z_e"].to(device), val_pack["f_e"].to(device), t=None
                )
                metrics = eval_metrics(
                    h_v.cpu(),
                    val_pack["z_raw"],
                    val_pack["z_norm"],
                    val_pack["subjects"],
                    val_pack["image_ids"],
                )
                if aux_v.get("gamma") is not None:
                    metrics["gamma_mean"] = float(aux_v["gamma"].float().mean().cpu())
                    metrics["res_ratio"] = float(
                        (aux_v["residual_norm"] / aux_v["h_g_norm"].clamp_min(1e-6))
                        .mean()
                        .cpu()
                    )

        row = {"epoch": epoch, "train_loss": train_loss, **{
            k: v for k, v in metrics.items() if k != "per_t"
        }}
        if "per_t" in metrics:
            row["per_t"] = metrics["per_t"]
        history.append(row)
        logger.info(
            "epoch={} loss={:.4f} cos={:.4f} mse={:.4f} 2way={:.4f} top1={:.4f} "
            "gamma={} step_cos={}".format(
                epoch,
                train_loss,
                metrics["cos_mean"],
                metrics["mse"],
                metrics["two_way"],
                metrics["top1"],
                "{:.4f}".format(metrics["gamma_mean"]) if "gamma_mean" in metrics else "-",
                "{:.4f}".format(metrics["step_cos_mean"])
                if "step_cos_mean" in metrics
                else "-",
            )
        )
        blob = {
            "model": model.state_dict(),
            "mode": mode,
            "loss": loss_name,
            "l2_out": False,
            "epoch": epoch,
            "val_cos": metrics["cos_mean"],
            "metrics": {k: v for k, v in metrics.items() if k != "per_t"},
            "per_t": metrics.get("per_t"),
            "n_params": n_params,
            "n_trainable": n_train,
            "r8_ckpt": os.path.abspath(args.r8_ckpt),
            "r10_ckpt": os.path.abspath(args.r10_ckpt),
            "feature_dir": os.path.abspath(args.feature_dir),
            "split_manifest": os.path.abspath(args.split_manifest),
            "clip_target_source": clip_src,
            "timesteps": list(timesteps),
            "seed": args.seed,
            "gamma_init": args.gamma_init,
        }
        torch.save(blob, os.path.join(out_dir, "model_last.pth"))
        if metrics["cos_mean"] > best_cos:
            best_cos = metrics["cos_mean"]
            torch.save(blob, os.path.join(out_dir, "model_best_semantic.pth"))
            with open(os.path.join(out_dir, "diag_best.json"), "w", encoding="utf-8") as f:
                json.dump({"per_t": metrics.get("per_t"), "metrics": row}, f, indent=2)

    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info(
        "DONE mode=%s best_cos=%.4f params=%d time=%.1fs -> %s",
        mode,
        best_cos,
        n_params,
        time.time() - t0,
        out_dir,
    )
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
