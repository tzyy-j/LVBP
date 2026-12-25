"""Train R13.2–R13.5 feature-level conditions (CLIP-aligned Z_E/F_E → IP embeds).

No MultiFreq / R8 / R10 dependency. EEG Stage1 already in OpenCLIP ViT-H space.

  R13.2  train light Global Head on Z_E → CLIP  (no residual)
  R13.3  freeze Global from R13.2; train local encode + static residual
  R13.4  freeze Global from R13.2; train local encode + timestep dynamic residual
  R13.5a clone R13.4, force γ≡0 (no retrain)
  R13.5b train static-query residual (ignore t)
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
    build_r13_model,
    normalize_r13_mode,
    r13_arch_mode,
)
from recon_common import normalize_image_id  # noqa: E402
from recon_train_prior import ensure_split_manifest, gather_split  # noqa: E402
from recon_train_r12 import eval_over_timesteps, sample_train_t  # noqa: E402
from recon_train_temporal import (  # noqa: E402
    compute_loss,
    eval_metrics,
    load_clip_targets,
)


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_r13")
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
    p.add_argument(
        "--mode",
        required=True,
        choices=["r13_2", "r13_3", "r13_4", "r13_5a", "r13_5b"],
    )
    p.add_argument(
        "--feature_dir",
        default=os.path.join(ROOT, "logs", "r13_cache", "features"),
    )
    p.add_argument(
        "--split_manifest",
        default=os.path.join(ROOT, "logs", "r13_cache", "split_manifest.json"),
    )
    p.add_argument(
        "--global_ckpt",
        default="",
        help="R13.2 model_best_semantic.pth (required for r13_3/r13_4/r13_5b)",
    )
    p.add_argument(
        "--clone_from",
        default="",
        help="For r13_5a: copy R13.4 weights then force γ=0",
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--gamma_init", type=float, default=0.01)
    args = p.parse_args()

    mode = normalize_r13_mode(args.mode)
    arch = r13_arch_mode(mode)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                **vars(args),
                "mode": mode,
                "arch_mode": arch,
                "timesteps": list(DEFAULT_TURBO_TIMESTEPS),
            },
            f,
            indent=2,
        )

    feat = args.feature_dir
    eeg_path = os.path.join(feat, "eeg_train.pt")
    clip_path = os.path.join(feat, "image_clip_vit_h.pt")
    if not os.path.isfile(eeg_path):
        raise FileNotFoundError(
            "missing {}; run scripts/r13_merge_export_features.py first".format(eeg_path)
        )
    if not os.path.isfile(clip_path):
        raise FileNotFoundError(clip_path)

    eeg_train = torch.load(eeg_path, weights_only=False)
    img_norm = torch.load(clip_path, weights_only=False)
    img_norm = {normalize_image_id(k): v for k, v in img_norm.items()}
    z_e, f_e, _zi, image_ids, concepts, subjects = gather_split(eeg_train, img_norm)
    z_raw, z_norm, clip_src = load_clip_targets(feat, image_ids)
    logger.info(
        "R13 feature_dir=%s clip_src=%s n=%d subjects=%s",
        feat,
        clip_src,
        len(image_ids),
        sorted(set(int(s) for s in subjects.tolist())),
    )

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

    # Freeze policy by mode
    if mode == "r13_2":
        freeze_g, freeze_l = False, True
    elif mode == "r13_5a":
        freeze_g, freeze_l = True, True
    else:
        # residual modes: freeze global head (loaded), train local + cond
        freeze_g, freeze_l = True, False

    model = build_r13_model(
        mode,
        gamma_init=args.gamma_init,
        freeze_global=freeze_g,
        freeze_local_encoder=freeze_l,
    ).to(device)

    cloned = False
    if mode == "r13_5a":
        if not args.clone_from or not os.path.isfile(args.clone_from):
            raise FileNotFoundError(
                "r13_5a requires --clone_from <R13.4 model_best_semantic.pth>"
            )
        src = torch.load(args.clone_from, map_location="cpu", weights_only=False)
        model.load_state_dict(src["model"], strict=True)
        cloned = True
        logger.info("cloned R13.4 → r13_5a (γ≡0) from %s", args.clone_from)
    elif mode != "r13_2":
        if not args.global_ckpt or not os.path.isfile(args.global_ckpt):
            raise FileNotFoundError(
                "{} requires --global_ckpt <R13.2 model_best_semantic.pth>".format(mode)
            )
        gblob = torch.load(args.global_ckpt, map_location="cpu", weights_only=False)
        gsd = gblob["model"] if isinstance(gblob, dict) and "model" in gblob else gblob
        # load only global_head.*
        head_sd = {
            k[len("global_head.") :]: v
            for k, v in gsd.items()
            if k.startswith("global_head.")
        }
        if not head_sd:
            # try net.* from bare MLP
            head_sd = {k: v for k, v in gsd.items() if k.startswith("net.")}
            if head_sd:
                model.global_head.load_state_dict(head_sd, strict=True)
            else:
                raise KeyError("no global_head.* in {}".format(args.global_ckpt))
        else:
            model.global_head.load_state_dict(head_sd, strict=True)
        logger.info("loaded Global Head from %s", args.global_ckpt)

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.trainable_parameters())
    logger.info(
        "mode=%s arch=%s params=%d trainable=%d", mode, arch, n_params, n_train
    )

    def pack_blob(metrics, epoch=0, per_t=None):
        return {
            "model": model.state_dict(),
            "mode": mode,
            "arch_mode": arch,
            "series": "R13",
            "loss": "mse",
            "l2_out": False,
            "epoch": epoch,
            "val_cos": metrics["cos_mean"],
            "metrics": {k: v for k, v in metrics.items() if k != "per_t"},
            "per_t": per_t if per_t is not None else metrics.get("per_t"),
            "n_params": n_params,
            "n_trainable": n_train if not cloned else 0,
            "global_ckpt": os.path.abspath(args.global_ckpt) if args.global_ckpt else None,
            "clone_from": os.path.abspath(args.clone_from) if args.clone_from else None,
            "feature_dir": os.path.abspath(feat),
            "split_manifest": os.path.abspath(args.split_manifest),
            "clip_target_source": clip_src,
            "timesteps": list(DEFAULT_TURBO_TIMESTEPS),
            "seed": args.seed,
            "gamma_init": args.gamma_init,
        }

    # Export / clone-only
    if mode == "r13_5a" or (mode == "r13_2" and n_train == 0):
        model.eval()
        with torch.no_grad():
            if mode == "r13_5a":
                metrics = eval_over_timesteps(
                    model, val_pack, device, DEFAULT_TURBO_TIMESTEPS
                )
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
        blob = pack_blob(metrics, 0, per_t)
        torch.save(blob, os.path.join(out_dir, "model_best_semantic.pth"))
        torch.save(blob, os.path.join(out_dir, "model_last.pth"))
        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump([{"epoch": 0, **blob["metrics"]}], f, indent=2)
        if per_t is not None:
            with open(os.path.join(out_dir, "diag_best.json"), "w", encoding="utf-8") as f:
                json.dump({"per_t": per_t, "metrics": blob["metrics"]}, f, indent=2)
        logger.info("DONE mode=%s best_cos=%.4f (clone/export)", mode, metrics["cos_mean"])
        print("DONE", out_dir)
        return

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr)
    best_cos = -1.0
    history = []
    t0 = time.time()
    timesteps = DEFAULT_TURBO_TIMESTEPS
    needs_t = mode == "r13_4"

    for epoch in range(args.epochs):
        model.train()
        if freeze_g:
            model.global_head.eval()
        loss_sum, n = 0.0, 0
        for batch in tqdm.tqdm(train_loader, desc="{} ep{}".format(mode, epoch)):
            z_b, f_b, zr, zn = [x.to(device) for x in batch]
            t_b = sample_train_t(z_b.shape[0], device, timesteps) if needs_t else None
            h_t, aux = model(z_b, f_b, t=t_b)
            loss, parts = compute_loss(h_t, zr, zn, "mse", 0.5, 0.07)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * z_b.shape[0]
            n += z_b.shape[0]
        train_loss = loss_sum / max(n, 1)

        model.eval()
        with torch.no_grad():
            if needs_t:
                metrics = eval_over_timesteps(
                    model, val_pack, device, timesteps, "mse"
                )
            else:
                h_v, aux_v = model(
                    val_pack["z_e"].to(device),
                    val_pack["f_e"].to(device),
                    t=None,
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

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{k: v for k, v in metrics.items() if k != "per_t"},
        }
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
                "{:.4f}".format(metrics["gamma_mean"])
                if "gamma_mean" in metrics
                else "-",
                "{:.4f}".format(metrics["step_cos_mean"])
                if "step_cos_mean" in metrics
                else "-",
            )
        )
        blob = pack_blob(metrics, epoch)
        torch.save(blob, os.path.join(out_dir, "model_last.pth"))
        if metrics["cos_mean"] > best_cos:
            best_cos = metrics["cos_mean"]
            torch.save(blob, os.path.join(out_dir, "model_best_semantic.pth"))
            with open(os.path.join(out_dir, "diag_best.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"per_t": metrics.get("per_t"), "metrics": row}, f, indent=2
                )

    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info(
        "DONE mode=%s best_cos=%.4f time=%.1fs -> %s",
        mode,
        best_cos,
        time.time() - t0,
        out_dir,
    )
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
