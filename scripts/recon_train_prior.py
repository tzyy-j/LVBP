"""Train diffusion prior (R1 / R2 / R2-static / R2-mean) on cached features.

Exp-R4 protocol:
  - concept-grouped train/val split (shared split_manifest.json)
  - fixed validation noise + timesteps
  - image_embed_scale ∈ {1,8,32}, clip_sample explicit
  - semantic checkpoint selection every --semantic_every epochs
  - saves prior_best_mse.pth / prior_best_semantic.pth / prior_last.pth

Usage:
  python scripts/recon_train_prior.py --mode r1 --image_embed_scale 32 --clip_sample 0 \\
    --feature_dir logs/recon_cache/features --split_manifest logs/recon_cache/split_manifest.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_prior import PRIOR_MODES, PriorWithEEGCondition, normalize_mode
from recon_common import (
    build_group_split,
    concept_from_image_id,
    data_fingerprint,
    get_scheduler,
    load_split_manifest,
    normalize_image_id,
    pack_checkpoint,
    save_split_manifest,
    semantic_report_per_subject,
    validate_split_manifest,
)


class ReconPriorDataset(Dataset):
    def __init__(self, z_e, f_e, z_i, subjects=None, image_ids=None, concepts=None,
                 fixed_noise=None, fixed_t=None):
        assert len(z_e) == len(f_e) == len(z_i)
        self.z_e = z_e
        self.f_e = f_e
        self.z_i = z_i
        self.subjects = subjects
        self.image_ids = image_ids
        self.concepts = concepts
        self.fixed_noise = fixed_noise
        self.fixed_t = fixed_t

    def __len__(self):
        return self.z_e.shape[0]

    def __getitem__(self, idx):
        out = {
            "z_e": self.z_e[idx],
            "f_e": self.f_e[idx],
            "z_i": self.z_i[idx],
            "idx": idx,
        }
        if self.subjects is not None:
            out["subject"] = int(self.subjects[idx])
        if self.image_ids is not None:
            out["image_id"] = self.image_ids[idx]
        if self.concepts is not None:
            out["concept"] = self.concepts[idx]
        if self.fixed_noise is not None:
            out["noise"] = self.fixed_noise[idx]
            out["t"] = self.fixed_t[idx]
        return out


def gather_split(eeg_dict, img_emb, subjects=None):
    """Return tensors + metadata lists. Compatible with old caches (keys only)."""
    if subjects is None:
        subjects = sorted(eeg_dict.keys())
    zs, fs, imgs, image_ids, concepts, subs = [], [], [], [], [], []
    miss = 0
    for sub in subjects:
        blob = eeg_dict[sub]
        keys = blob["keys"]
        for i, k in enumerate(keys):
            kid = normalize_image_id(k)
            if kid not in img_emb and k not in img_emb:
                miss += 1
                continue
            emb = img_emb[kid] if kid in img_emb else img_emb[k]
            zs.append(blob["z_e"][i])
            fs.append(blob["f_e"][i])
            imgs.append(emb)
            image_ids.append(kid)
            concepts.append(concept_from_image_id(kid))
            subs.append(int(sub))
    if miss:
        print("warning: missing image embeds:", miss)
    return (
        torch.stack(zs, 0),
        torch.stack(fs, 0),
        torch.stack(imgs, 0),
        image_ids,
        concepts,
        torch.tensor(subs, dtype=torch.long),
    )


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


def ensure_split_manifest(
    split_path,
    image_ids,
    concepts,
    subjects,
    val_ratio,
    seed,
    group_by,
    logger,
):
    fp = data_fingerprint(image_ids, concepts, subjects)
    if split_path and os.path.isfile(split_path):
        man = load_split_manifest(split_path)
        validate_split_manifest(man, image_ids, concepts, subjects)
        man_gb = man.get("group_by")
        if man_gb is None:
            raise RuntimeError(
                "split_manifest missing group_by (path={}). "
                "Refuse to reuse; recreate with --group_by {}.".format(
                    split_path, group_by
                )
            )
        if man_gb != group_by:
            raise RuntimeError(
                "split_manifest group_by={!r} != requested {!r} (path={}). "
                "Refuse to reuse; pass a matching manifest or recreate.".format(
                    man_gb, group_by, split_path
                )
            )
        logger.info(
            "loaded+validated split_manifest %s group_by=%s sha256=%s",
            split_path, man_gb, fp,
        )
        man["_path"] = split_path
        return man

    if group_by == "concept":
        groups = concepts
    else:
        groups = image_ids
    tr_idx, val_idx, meta = build_group_split(groups, val_ratio=val_ratio, seed=seed)

    tr_imgs = set(image_ids[i] for i in tr_idx)
    va_imgs = set(image_ids[i] for i in val_idx)
    tr_cons = set(concepts[i] for i in tr_idx)
    va_cons = set(concepts[i] for i in val_idx)
    overlap_img = sorted(tr_imgs & va_imgs)
    overlap_con = sorted(tr_cons & va_cons)
    if overlap_img:
        raise RuntimeError("train/val image_id overlap: {} ids".format(len(overlap_img)))
    if group_by == "concept" and overlap_con:
        raise RuntimeError("train/val concept overlap: {}".format(overlap_con[:10]))

    man = {
        "group_by": group_by,
        "seed": seed,
        "val_ratio": val_ratio,
        "meta": meta,
        "train_indices": tr_idx,
        "val_indices": val_idx,
        "n_samples": len(image_ids),
        "data_sha256": fp,
        "ordered_image_ids": [normalize_image_id(x) for x in image_ids],
        "ordered_concepts": list(concepts),
        "ordered_subjects": [int(x) for x in subjects],
        "image_id_overlap": 0,
        "concept_overlap": 0,
        "train_image_ids": sorted(tr_imgs),
        "val_image_ids": sorted(va_imgs),
        "train_concepts": sorted(tr_cons),
        "val_concepts": sorted(va_cons),
    }
    out = split_path or os.path.join(ROOT, "logs", "recon_cache", "split_manifest.json")
    save_split_manifest(out, man)
    logger.info(
        "wrote split_manifest %s train=%d val=%d groups_train=%d groups_val=%d sha256=%s",
        out,
        len(tr_idx),
        len(val_idx),
        meta["n_train_groups"],
        meta["n_val_groups"],
        fp,
    )
    man["_path"] = out
    return man


@torch.no_grad()
def sample_prior_batch(
    model,
    z_e,
    f_e,
    scheduler,
    image_embed_scale,
    num_inference_steps=50,
    guidance_scale=2.0,
    generator=None,
):
    """Sample embeds then divide by scale; return unnormalized-scale prediction."""
    device = z_e.device
    model.eval()
    N = z_e.shape[0]
    try:
        from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
            retrieve_timesteps,
        )

        timesteps, _ = retrieve_timesteps(scheduler, num_inference_steps, device, None)
    except Exception:
        scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = scheduler.timesteps

    h_t = torch.randn(
        N, model.embed_dim, generator=generator, device=device, dtype=z_e.dtype
    )
    # match training: start in scaled space (noise ~ N(0,I) already at that scale)
    for t_val in timesteps:
        t = torch.ones(N, dtype=torch.long, device=device) * int(t_val)
        if guidance_scale == 0:
            noise_pred = model(h_t, t, z_e, f_e, drop_cond=True)
        else:
            cond = model(h_t, t, z_e, f_e, drop_cond=False)
            uncond = model(h_t, t, z_e, f_e, drop_cond=True)
            noise_pred = uncond + guidance_scale * (cond - uncond)
        h_t = scheduler.step(noise_pred, int(t_val), h_t, generator=generator).prev_sample
    # restore to unit-sphere CLIP scale used by IP-Adapter / GT cache
    h_raw = h_t
    h_unit = h_raw / max(float(image_embed_scale), 1e-8)
    return h_unit, h_raw


def ckpt_meta(args, mode, epoch, extra=None):
    meta = {
        "mode": mode,
        "epoch": epoch,
        "image_embed_scale": float(args.image_embed_scale),
        "clip_sample": bool(args.clip_sample),
        "prediction_type": args.prediction_type,
        "num_train_timesteps": args.num_train_timesteps,
        "seed": args.seed,
        "cfg_drop": args.cfg_drop,
        "feature_dir": os.path.abspath(args.feature_dir),
        "split_manifest": os.path.abspath(args.split_manifest)
        if args.split_manifest
        else None,
        "prior_steps": args.prior_steps,
        "prior_guidance": args.prior_guidance,
    }
    if extra:
        meta.update(extra)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=["r1", "r2", "r2_dynamic", "r2_static", "r2_mean"],
        required=True,
    )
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
    p.add_argument("--cfg_drop", type=float, default=0.1)
    p.add_argument("--image_embed_scale", type=float, default=1.0)
    p.add_argument(
        "--clip_sample",
        type=int,
        default=0,
        help="1=True, 0=False (DDPMScheduler clip_sample)",
    )
    p.add_argument("--prediction_type", default="epsilon")
    p.add_argument("--num_train_timesteps", type=int, default=1000)
    p.add_argument("--semantic_every", type=int, default=5)
    p.add_argument("--prior_steps", type=int, default=50)
    p.add_argument("--prior_guidance", type=float, default=2.0)
    p.add_argument("--semantic_sample_seed", type=int, default=42)
    p.add_argument("--max_semantic_val", type=int, default=0, help="0=all val samples")
    args = p.parse_args()
    args.clip_sample = bool(args.clip_sample)
    mode = normalize_mode(args.mode)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = args.out_dir or os.path.join(
        ROOT,
        "logs",
        "recon_{}_s{}_clip{}".format(
            mode, int(args.image_embed_scale), int(args.clip_sample)
        ),
        time.strftime("%Y-%m-%d-%H-%M"),
    )
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    eeg_train = torch.load(os.path.join(args.feature_dir, "eeg_train.pt"), weights_only=False)
    img_emb = torch.load(os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False)
    # normalize img_emb keys
    img_emb = {normalize_image_id(k): v for k, v in img_emb.items()}

    z_e, f_e, z_i, image_ids, concepts, subjects = gather_split(eeg_train, img_emb)
    logger.info(
        "pairs=%d z_e=%s scale=%.1f clip_sample=%s mode=%s",
        z_e.shape[0],
        tuple(z_e.shape),
        args.image_embed_scale,
        args.clip_sample,
        mode,
    )

    man = ensure_split_manifest(
        args.split_manifest,
        image_ids,
        concepts,
        subjects.tolist(),
        args.val_ratio,
        args.seed,
        args.group_by,
        logger,
    )
    # copy manifest into run dir
    with open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    args.split_manifest = man.get("_path") or args.split_manifest

    tr_idx = man["train_indices"]
    val_idx = man["val_indices"]

    # Fixed validation noise (shared across epochs & models via seed)
    g_val = torch.Generator().manual_seed(args.seed + 7919)
    n_val = len(val_idx)
    fixed_noise = torch.randn(n_val, z_i.shape[-1], generator=g_val)
    fixed_t = torch.randint(0, args.num_train_timesteps, (n_val,), generator=g_val)
    torch.save(
        {"noise": fixed_noise, "t": fixed_t, "val_indices": val_idx, "seed": args.seed + 7919},
        os.path.join(out_dir, "fixed_val_noise.pt"),
    )

    train_set = ReconPriorDataset(z_e[tr_idx], f_e[tr_idx], z_i[tr_idx],
                                  subjects[tr_idx], [image_ids[i] for i in tr_idx],
                                  [concepts[i] for i in tr_idx])
    val_set = ReconPriorDataset(
        z_e[val_idx], f_e[val_idx], z_i[val_idx],
        subjects[val_idx], [image_ids[i] for i in val_idx], [concepts[i] for i in val_idx],
        fixed_noise=fixed_noise, fixed_t=fixed_t,
    )

    g_loader = torch.Generator()
    g_loader.manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=g_loader,
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    model = PriorWithEEGCondition(mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    noise_sched = get_scheduler(
        num_train_timesteps=args.num_train_timesteps,
        prediction_type=args.prediction_type,
        clip_sample=args.clip_sample,
    )
    num_train_timesteps = getattr(
        getattr(noise_sched, "config", None), "num_train_timesteps", args.num_train_timesteps
    )
    scale = float(args.image_embed_scale)

    best_mse = float("inf")
    best_cos = -float("inf")
    history = []

    # semantic eval tensors (val) — keep subject/image_id for per-subject protocol
    z_e_val = z_e[val_idx]
    f_e_val = f_e[val_idx]
    z_i_val = z_i[val_idx]
    sub_val = subjects[val_idx]
    img_val = [image_ids[i] for i in val_idx]
    if args.max_semantic_val > 0 and args.max_semantic_val < len(val_idx):
        z_e_val = z_e_val[: args.max_semantic_val]
        f_e_val = f_e_val[: args.max_semantic_val]
        z_i_val = z_i_val[: args.max_semantic_val]
        sub_val = sub_val[: args.max_semantic_val]
        img_val = img_val[: args.max_semantic_val]

    for epoch in range(args.epochs):
        model.train()
        loss_sum, n_samp = 0.0, 0
        for batch in tqdm.tqdm(train_loader, desc="epoch {}".format(epoch)):
            z_e_b = batch["z_e"].to(device)
            f_e_b = batch["f_e"].to(device)
            z_i_b = batch["z_i"].to(device) * scale
            B = z_i_b.shape[0]
            noise = torch.randn_like(z_i_b)
            t = torch.randint(0, num_train_timesteps, (B,), device=device)
            noisy = noise_sched.add_noise(z_i_b, noise, t)
            drop = torch.rand(1).item() < args.cfg_drop
            pred = model(noisy, t, z_e_b, f_e_b, drop_cond=drop)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item() * B
            n_samp += B
        train_loss = loss_sum / max(n_samp, 1)

        # ---- fixed-noise val MSE (sample-weighted) ----
        model.eval()
        v_sum, v_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                z_e_b = batch["z_e"].to(device)
                f_e_b = batch["f_e"].to(device)
                z_i_b = batch["z_i"].to(device) * scale
                noise = batch["noise"].to(device)
                t = batch["t"].to(device).long()
                B = z_i_b.shape[0]
                noisy = noise_sched.add_noise(z_i_b, noise, t)
                pred = model(noisy, t, z_e_b, f_e_b, drop_cond=False)
                v_sum += F.mse_loss(pred, noise, reduction="sum").item()
                v_n += noise.numel()
        val_loss = v_sum / max(v_n, 1)
        gamma = float(model.gamma.detach().cpu()) if model.gamma is not None else 0.0

        row = {
            "epoch": epoch,
            "train_mse": train_loss,
            "val_mse": val_loss,
            "gamma": gamma,
        }

        # ---- semantic selection ----
        do_sem = (epoch % args.semantic_every == 0) or (epoch == args.epochs - 1)
        if do_sem:
            g_sem = torch.Generator(device=device)
            g_sem.manual_seed(args.semantic_sample_seed)
            # fresh scheduler copy for sampling
            samp_sched = get_scheduler(
                num_train_timesteps=args.num_train_timesteps,
                prediction_type=args.prediction_type,
                clip_sample=args.clip_sample,
            )
            hs = []
            bs = min(64, z_e_val.shape[0])
            for s in range(0, z_e_val.shape[0], bs):
                e = min(s + bs, z_e_val.shape[0])
                h_u, _ = sample_prior_batch(
                    model,
                    z_e_val[s:e].to(device),
                    f_e_val[s:e].to(device),
                    samp_sched,
                    scale,
                    num_inference_steps=args.prior_steps,
                    guidance_scale=args.prior_guidance,
                    generator=g_sem,
                )
                hs.append(h_u.cpu())
            h_all = torch.cat(hs, 0)
            sem = semantic_report_per_subject(
                h_all, z_i_val, sub_val.tolist(), img_val, seed=0
            )
            row["val_cos"] = sem["cos_mean"]
            row["val_two_way"] = sem["two_way"]
            row["val_top1"] = sem["top1"]
            row["val_top5"] = sem["top5"]
            row["pred_norm_mean"] = sem["pred_norm_mean"]
            row["semantic_protocol"] = sem.get("protocol")
            logger.info(
                "epoch={} train_mse={:.6f} val_mse={:.6f} val_cos={:.4f} "
                "2way={:.4f} top1={:.4f} top5={:.4f} gamma={:.4f} [{}]".format(
                    epoch, train_loss, val_loss, sem["cos_mean"], sem["two_way"],
                    sem["top1"], sem["top5"], gamma, sem.get("protocol"),
                )
            )
            if sem["cos_mean"] > best_cos:
                best_cos = sem["cos_mean"]
                torch.save(
                    pack_checkpoint(
                        model,
                        ckpt_meta(
                            args, mode, epoch,
                            {"val_mse": val_loss, "val_cos": best_cos, "semantic": sem},
                        ),
                    ),
                    os.path.join(out_dir, "prior_best_semantic.pth"),
                )
                logger.info("saved prior_best_semantic.pth val_cos={:.4f}".format(best_cos))
        else:
            logger.info(
                "epoch={} train_mse={:.6f} val_mse={:.6f} gamma={:.4f}".format(
                    epoch, train_loss, val_loss, gamma
                )
            )

        history.append(row)

        if val_loss < best_mse:
            best_mse = val_loss
            torch.save(
                pack_checkpoint(
                    model,
                    ckpt_meta(args, mode, epoch, {"val_mse": best_mse, "val_cos": row.get("val_cos")}),
                ),
                os.path.join(out_dir, "prior_best_mse.pth"),
            )
            # keep legacy name pointing at mse-best for old scripts
            torch.save(
                pack_checkpoint(
                    model,
                    ckpt_meta(args, mode, epoch, {"val_mse": best_mse}),
                ),
                os.path.join(out_dir, "prior_best.pth"),
            )
            logger.info("saved prior_best_mse.pth val_mse={:.6f}".format(best_mse))

        torch.save(
            pack_checkpoint(
                model,
                ckpt_meta(args, mode, epoch, {"val_mse": val_loss, "val_cos": row.get("val_cos")}),
            ),
            os.path.join(out_dir, "prior_last.pth"),
        )

    logger.info("===============================================================")
    logger.info("Prior training finished mode=%s scale=%s", mode, scale)
    logger.info("BEST val_mse=%.6f BEST val_cos=%.4f", best_mse, best_cos)
    logger.info("===============================================================")
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
