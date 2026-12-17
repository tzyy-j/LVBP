"""Feature-level diagnostics R3.1–R3.6 for R1/R2 diffusion priors (no retraining).

R3.1  residual magnitude  r_t = ||gamma Z_T^t|| / ||Z_E||
R3.2  temporal attention over 50 prior steps (window aggregates)
R3.3  cos(predicted_embed, true Z_I) for R1 and R2
R3.4  R2 with gamma forced to 0 at inference
R3.5  shuffle EEG condition then resample prior
R3.6  GT CLIP embeds → optional IP-Adapter upper bound (--run_sdxl)

Usage (GPU recommended; phase1–5 are feature-only):
  python scripts/recon_diagnose_prior.py \\
    --r1_ckpt logs/recon_r1/<ts>/prior_best.pth \\
    --r2_ckpt logs/recon_r2/<ts>/prior_best.pth \\
    --feature_dir logs/recon_cache/features \\
    --out_dir logs/recon_diagnose/<ts>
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_prior import PriorWithEEGCondition, normalize_mode
from recon_common import load_checkpoint_meta


def create_logger(path):
    os.makedirs(path, exist_ok=True)
    logger = logging.getLogger("recon_diagnose")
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


def parse_subjects(spec: str):
    if "-" in spec and "," not in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def find_latest_prior(mode: str) -> str:
    parent = os.path.join(ROOT, "logs", "recon_{}".format(mode))
    if not os.path.isdir(parent):
        raise FileNotFoundError(parent)
    cands = []
    for name in os.listdir(parent):
        p = os.path.join(parent, name, "prior_best.pth")
        if os.path.isfile(p):
            cands.append(p)
    if not cands:
        raise FileNotFoundError("no prior_best.pth under {}".format(parent))
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def load_prior(ckpt_path: str, device):
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = load_checkpoint_meta(blob)
    mode = normalize_mode(blob.get("mode", meta.get("mode", "r1")))
    model = PriorWithEEGCondition(mode=mode).to(device)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()
    meta.update({
        "ckpt": ckpt_path,
        "mode": mode,
        "epoch": blob.get("epoch"),
        "val_mse": blob.get("val_mse"),
        "val_cos": blob.get("val_cos"),
        "gamma": float(model.gamma.detach().cpu()) if model.gamma is not None else None,
    })
    if meta.get("_compat_warning"):
        print("WARNING:", meta["_compat_warning"])
    return model, meta


def get_scheduler():
    from diffusers.schedulers import DDPMScheduler

    return DDPMScheduler(num_train_timesteps=1000)


def gather_test(eeg_test, img_emb, subjects, max_images=0):
    """Flatten test pairs with matched Z_I. Returns tensors + keys + subject ids."""
    zs, fs, imgs, keys, subs = [], [], [], [], []
    miss = 0
    for sub in subjects:
        blob = eeg_test[sub]
        n = len(blob["keys"])
        if max_images > 0:
            n = min(n, max_images)
        for i in range(n):
            k = blob["keys"][i]
            if k not in img_emb:
                miss += 1
                continue
            zs.append(blob["z_e"][i])
            fs.append(blob["f_e"][i])
            imgs.append(img_emb[k])
            keys.append(k)
            subs.append(sub)
    if miss:
        print("warning: missing image embeds:", miss)
    return (
        torch.stack(zs, 0),
        torch.stack(fs, 0),
        torch.stack(imgs, 0),
        keys,
        subs,
    )


@torch.no_grad()
def sample_prior_embeds(
    model,
    z_e,
    f_e,
    scheduler,
    num_inference_steps=50,
    guidance_scale=2.0,
    generator=None,
    force_gamma_zero=False,
):
    device = z_e.device
    model.eval()
    N = z_e.shape[0]

    gamma_backup = None
    if force_gamma_zero and model.gamma is not None:
        gamma_backup = model.gamma.data.clone()
        model.gamma.data.zero_()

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
    for t_val in timesteps:
        t = torch.ones(N, dtype=torch.long, device=device) * int(t_val)
        if guidance_scale == 0:
            noise_pred = model(h_t, t, z_e, f_e, drop_cond=True)
        else:
            noise_pred_cond = model(h_t, t, z_e, f_e, drop_cond=False)
            noise_pred_uncond = model(h_t, t, z_e, f_e, drop_cond=True)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_cond - noise_pred_uncond
            )
        h_t = scheduler.step(
            noise_pred, int(t_val), h_t, generator=generator
        ).prev_sample

    if gamma_backup is not None:
        model.gamma.data.copy_(gamma_backup)
    return h_t


def batch_sample(
    model,
    z_e,
    f_e,
    scheduler,
    batch_size,
    steps,
    guidance,
    seed,
    device,
    force_gamma_zero=False,
    shuffle_eeg=False,
    shuffle_seed=12345,
    desc="sample",
):
    """If shuffle_eeg: permute EEG globally with shuffle_seed; keep sampling seed fixed
    so noise trajectory matches the unshuffled run (fair EEG-ablation).
    """
    z_use, f_use = z_e, f_e
    if shuffle_eeg:
        perm = torch.randperm(
            z_e.shape[0], generator=torch.Generator().manual_seed(shuffle_seed)
        )
        z_use = z_e[perm]
        f_use = f_e[perm]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    outs = []
    for start in tqdm.tqdm(range(0, z_use.shape[0], batch_size), desc=desc):
        end = min(start + batch_size, z_use.shape[0])
        h = sample_prior_embeds(
            model,
            z_use[start:end].to(device),
            f_use[start:end].to(device) if f_use is not None else None,
            scheduler,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
            force_gamma_zero=force_gamma_zero,
        )
        outs.append(h.cpu())
    return torch.cat(outs, 0)


def cosine_stats(pred, target):
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    cos = (p * t).sum(dim=-1)
    return {
        "mean": float(cos.mean()),
        "std": float(cos.std()),
        "median": float(cos.median()),
        "p10": float(cos.quantile(0.1)),
        "p90": float(cos.quantile(0.9)),
        "n": int(cos.numel()),
    }


def two_way_ident(pred, target):
    """Simple 2-way identification on normalized embeds (pred vs true + random neg)."""
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    N = p.shape[0]
    # pairwise cos with all targets; for each i, compare cos(p_i,t_i) vs cos(p_i,t_j)
    sim = p @ t.T  # N,N
    correct = 0
    trials = 0
    g = torch.Generator().manual_seed(0)
    for i in range(N):
        pos = sim[i, i]
        # one random negative != i
        j = torch.randint(0, N - 1, (1,), generator=g).item()
        if j >= i:
            j += 1
        neg = sim[i, j]
        correct += int(pos > neg)
        trials += 1
    return {"acc": correct / max(trials, 1), "n": trials}


@torch.no_grad()
def diagnose_r31_residual(model, z_e, f_e, device, n_samples=256, seed=0):
    """R3.1: ||gamma Z_T|| / ||Z_E|| across diffusion timesteps."""
    assert model.temporal is not None and model.gamma is not None
    n = min(n_samples, z_e.shape[0])
    idx = torch.randperm(z_e.shape[0], generator=torch.Generator().manual_seed(seed))[:n]
    zb = z_e[idx].to(device)
    fb = f_e[idx].to(device)
    gamma = float(model.gamma.detach().cpu())
    # cover train schedule extremes + mid
    ts = [0, 50, 100, 250, 500, 750, 999]
    rows = []
    for t_val in ts:
        t = torch.full((n,), t_val, device=device, dtype=torch.long)
        z_t = model.temporal(t, fb)
        ze_n = zb.norm(dim=-1)
        zt_n = z_t.norm(dim=-1)
        residual = (model.gamma * z_t).norm(dim=-1)
        r = residual / ze_n.clamp_min(1e-6)
        # also cosine between Z_E and Z_T
        cos_ez = F.cosine_similarity(zb, z_t, dim=-1)
        rows.append(
            {
                "t": t_val,
                "gamma": gamma,
                "||Z_E||_mean": float(ze_n.mean()),
                "||Z_T||_mean": float(zt_n.mean()),
                "||gamma Z_T||_mean": float(residual.mean()),
                "r_t_mean": float(r.mean()),
                "r_t_std": float(r.std()),
                "r_t_median": float(r.median()),
                "cos(Z_E,Z_T)_mean": float(cos_ez.mean()),
            }
        )
    return {"gamma": gamma, "n": n, "by_timestep": rows}


@torch.no_grad()
def temporal_attn_weights(temporal, t: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
    """Attention over 60 tokens (B,60). Works even if TemporalAttention.forward
    has no return_attn= (older server checkpoints / unsynced recon_prior.py).
    """
    from models.recon_prior import sinusoidal_time_embed

    B, n, m, k = f_e.shape
    tokens = f_e.permute(0, 1, 3, 2).reshape(B, temporal.n_tokens, m)
    h = temporal.token_proj(tokens)
    pe = temporal.pos_mlp(sinusoidal_time_embed(temporal.token_time, temporal.token_dim))
    h = h + pe.unsqueeze(0)
    q = temporal.W_q(temporal.t_embed(t)).unsqueeze(1)
    keys = temporal.W_k(h)
    scale = temporal.token_dim ** -0.5
    attn = torch.softmax((q @ keys.transpose(-1, -2)) * scale, dim=-1)  # B,1,60
    return attn.squeeze(1)


@torch.no_grad()
def diagnose_r32_attn(model, z_e, f_e, device, n_samples=64, seed=0, steps=50):
    """R3.2: mean attention over 60 tokens across prior inference timesteps."""
    assert model.temporal is not None
    n = min(n_samples, z_e.shape[0])
    idx = torch.randperm(z_e.shape[0], generator=torch.Generator().manual_seed(seed))[:n]
    fb = f_e[idx].to(device)

    scheduler = get_scheduler()
    try:
        from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
            retrieve_timesteps,
        )

        timesteps, _ = retrieve_timesteps(scheduler, steps, device, None)
    except Exception:
        scheduler.set_timesteps(steps, device=device)
        timesteps = scheduler.timesteps

    # (T, 60) mean attn; also (T, 6) window aggregates
    attn_steps = []
    win_steps = []
    t_list = []
    for t_val in timesteps:
        t = torch.full((n,), int(t_val), device=device, dtype=torch.long)
        attn = temporal_attn_weights(model.temporal, t, fb)  # n,60
        mean_a = attn.mean(0).cpu()  # 60
        attn_steps.append(mean_a)
        win = mean_a.view(6, 10).sum(-1)  # 6 windows
        win_steps.append(win)
        t_list.append(int(t_val))

    attn_mat = torch.stack(attn_steps, 0)  # T,60
    win_mat = torch.stack(win_steps, 0)  # T,6
    # dynamics: how much does attn change across steps?
    # mean absolute difference between consecutive steps
    if attn_mat.shape[0] > 1:
        step_delta = (attn_mat[1:] - attn_mat[:-1]).abs().mean().item()
        win_delta = (win_mat[1:] - win_mat[:-1]).abs().mean().item()
        # entropy of mean attn at early/mid/late
        def ent(p):
            p = p.clamp_min(1e-12)
            p = p / p.sum()
            return float(-(p * p.log()).sum())

        early, mid, late = 0, attn_mat.shape[0] // 2, attn_mat.shape[0] - 1
        entropy = {
            "early_t": t_list[early],
            "early_H": ent(attn_mat[early]),
            "mid_t": t_list[mid],
            "mid_H": ent(attn_mat[mid]),
            "late_t": t_list[late],
            "late_H": ent(attn_mat[late]),
        }
    else:
        step_delta = win_delta = 0.0
        entropy = {}

    # max-token stability: argmax token id per step
    argmax_ids = attn_mat.argmax(-1).tolist()
    unique_argmax = len(set(argmax_ids))

    return {
        "timesteps": t_list,
        "attn_mean_T60": attn_mat.tolist(),
        "win_mean_T6": win_mat.tolist(),
        "mean_abs_delta_token": step_delta,
        "mean_abs_delta_window": win_delta,
        "argmax_token_per_step": argmax_ids,
        "n_unique_argmax_tokens": unique_argmax,
        "entropy": entropy,
        "n_samples": n,
    }


def scale_probe(z_i, seed=0):
    """Sanity: ||Z_I|| vs ||eps|| and recommended sqrt(d) scale."""
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(z_i.shape, generator=g)
    d = z_i.shape[-1]
    return {
        "embed_dim": d,
        "||Z_I||_mean": float(z_i.float().norm(dim=-1).mean()),
        "||eps||_mean": float(eps.norm(dim=-1).mean()),
        "||eps||_expected_approx": float(d ** 0.5),
        "recommended_image_embed_scale": float(d ** 0.5),
        "note": "DALL-E2/Katherine: train on Z_I * sqrt(d); ATM EEG_Image_decode does NOT scale.",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--r1_ckpt", default=None)
    p.add_argument("--r2_ckpt", default=None)
    p.add_argument(
        "--feature_dir",
        default=os.path.join(ROOT, "logs", "recon_cache", "features"),
    )
    p.add_argument("--out_dir", default=None)
    p.add_argument("--subjects", default="1-10")
    p.add_argument("--max_images", type=int, default=0, help="per subject; 0=all")
    p.add_argument("--prior_steps", type=int, default=50)
    p.add_argument("--prior_guidance", type=float, default=2.0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--r31_n", type=int, default=256)
    p.add_argument("--r32_n", type=int, default=64)
    p.add_argument(
        "--skip",
        default="",
        help="comma list: r31,r32,r33,r34,r35,r36,scale",
    )
    p.add_argument(
        "--run_sdxl",
        action="store_true",
        help="R3.6: decode GT CLIP embeds with IP-Adapter (needs SDXL weights)",
    )
    p.add_argument(
        "--sdxl_path",
        default=os.environ.get("SDXL_TURBO_PATH", "stabilityai/sdxl-turbo"),
    )
    p.add_argument(
        "--ip_adapter_repo",
        default=os.environ.get("IP_ADAPTER_PATH", "h94/IP-Adapter"),
    )
    p.add_argument("--sdxl_steps", type=int, default=4)
    p.add_argument("--r36_max", type=int, default=50, help="GT→SDXL images to generate")
    args = p.parse_args()

    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "recon_diagnose", time.strftime("%Y-%m-%d-%H-%M")
    )
    os.makedirs(out_dir, exist_ok=True)
    logger = create_logger(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    subjects = parse_subjects(args.subjects)
    eeg_test = torch.load(
        os.path.join(args.feature_dir, "eeg_test.pt"), weights_only=False
    )
    img_emb = torch.load(
        os.path.join(args.feature_dir, "image_clip_vit_h.pt"), weights_only=False
    )
    z_e, f_e, z_i, keys, subs = gather_test(
        eeg_test, img_emb, subjects, max_images=args.max_images
    )
    logger.info(
        "test pairs N=%d z_e=%s f_e=%s z_i=%s",
        z_e.shape[0],
        tuple(z_e.shape),
        tuple(f_e.shape),
        tuple(z_i.shape),
    )

    report = {"n": z_e.shape[0], "subjects": subjects}

    # ---- scale probe (supports the Z_I vs noise hypothesis) ----
    if "scale" not in skip:
        report["scale_probe"] = scale_probe(z_i, seed=args.seed)
        logger.info("scale_probe: %s", json.dumps(report["scale_probe"]))

    r1_ckpt = args.r1_ckpt or find_latest_prior("r1")
    r2_ckpt = args.r2_ckpt or find_latest_prior("r2")
    model_r1, meta_r1 = load_prior(r1_ckpt, device)
    model_r2, meta_r2 = load_prior(r2_ckpt, device)
    report["r1_meta"] = meta_r1
    report["r2_meta"] = meta_r2
    logger.info("R1 meta %s", meta_r1)
    logger.info("R2 meta %s", meta_r2)

    scheduler = get_scheduler()

    # ---- R3.1 ----
    if "r31" not in skip:
        logger.info("=== R3.1 residual magnitude ===")
        report["r31"] = diagnose_r31_residual(
            model_r2, z_e, f_e, device, n_samples=args.r31_n, seed=args.seed
        )
        for row in report["r31"]["by_timestep"]:
            logger.info(
                "t=%d ||Z_T||=%.4f ||gZ_T||=%.4f r_t=%.4f cos(EZ)=%.4f",
                row["t"],
                row["||Z_T||_mean"],
                row["||gamma Z_T||_mean"],
                row["r_t_mean"],
                row["cos(Z_E,Z_T)_mean"],
            )

    # ---- R3.2 ----
    if "r32" not in skip:
        logger.info("=== R3.2 temporal attention dynamics ===")
        report["r32"] = diagnose_r32_attn(
            model_r2,
            z_e,
            f_e,
            device,
            n_samples=args.r32_n,
            seed=args.seed,
            steps=args.prior_steps,
        )
        logger.info(
            "attn delta_token=%.6f delta_win=%.6f unique_argmax=%d entropy=%s",
            report["r32"]["mean_abs_delta_token"],
            report["r32"]["mean_abs_delta_window"],
            report["r32"]["n_unique_argmax_tokens"],
            report["r32"]["entropy"],
        )
        torch.save(
            {
                "timesteps": report["r32"]["timesteps"],
                "attn_mean_T60": torch.tensor(report["r32"]["attn_mean_T60"]),
                "win_mean_T6": torch.tensor(report["r32"]["win_mean_T6"]),
            },
            os.path.join(out_dir, "r32_attn.pt"),
        )
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            win = torch.tensor(report["r32"]["win_mean_T6"])  # T,6
            fig, ax = plt.subplots(figsize=(8, 3.2))
            im = ax.imshow(win.T.numpy(), aspect="auto", origin="lower", cmap="viridis")
            ax.set_xlabel("prior step index (noise→clean)")
            ax.set_ylabel("EEG window")
            ax.set_yticks(range(6))
            ax.set_title("R3.2 mean attention mass per window")
            fig.colorbar(im, ax=ax, fraction=0.046)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "r32_attn_windows.png"), dpi=140)
            plt.close(fig)
            logger.info("wrote r32_attn_windows.png")
        except Exception as e:
            logger.warning("skip attn plot: %s", e)

    # ---- R3.3 R1/R2 predicted embeds vs Z_I ----
    pred_cache = {}
    if "r33" not in skip or "r34" not in skip or "r35" not in skip:
        logger.info("=== R3.3 sample R1 / R2 priors ===")
        h_r1 = batch_sample(
            model_r1,
            z_e,
            f_e,
            scheduler,
            args.batch_size,
            args.prior_steps,
            args.prior_guidance,
            args.seed,
            device,
            desc="r1",
        )
        h_r2 = batch_sample(
            model_r2,
            z_e,
            f_e,
            scheduler,
            args.batch_size,
            args.prior_steps,
            args.prior_guidance,
            args.seed,
            device,
            desc="r2",
        )
        pred_cache["r1"] = h_r1
        pred_cache["r2"] = h_r2
        torch.save({"h": h_r1, "keys": keys, "subjects": subs}, os.path.join(out_dir, "pred_r1.pt"))
        torch.save({"h": h_r2, "keys": keys, "subjects": subs}, os.path.join(out_dir, "pred_r2.pt"))

        if "r33" not in skip:
            report["r33"] = {
                "r1_cos": cosine_stats(h_r1, z_i),
                "r2_cos": cosine_stats(h_r2, z_i),
                "r1_2way": two_way_ident(h_r1, z_i),
                "r2_2way": two_way_ident(h_r2, z_i),
                "gt_self_cos": cosine_stats(z_i, z_i),  # should be 1.0
                "pred_norm": {
                    "r1_||h||_mean": float(h_r1.float().norm(dim=-1).mean()),
                    "r2_||h||_mean": float(h_r2.float().norm(dim=-1).mean()),
                    "z_i_|| ||_mean": float(z_i.float().norm(dim=-1).mean()),
                },
            }
            logger.info("R3.3 %s", json.dumps(report["r33"], indent=2))

    # ---- R3.4 gamma=0 ----
    if "r34" not in skip:
        logger.info("=== R3.4 R2 with gamma=0 ===")
        h_g0 = batch_sample(
            model_r2,
            z_e,
            f_e,
            scheduler,
            args.batch_size,
            args.prior_steps,
            args.prior_guidance,
            args.seed,
            device,
            force_gamma_zero=True,
            desc="r2_gamma0",
        )
        torch.save(
            {"h": h_g0, "keys": keys, "subjects": subs},
            os.path.join(out_dir, "pred_r2_gamma0.pt"),
        )
        base = pred_cache.get("r2")
        report["r34"] = {
            "r2_gamma0_cos": cosine_stats(h_g0, z_i),
            "r2_gamma0_2way": two_way_ident(h_g0, z_i),
        }
        if base is not None:
            report["r34"]["cos(r2, r2_gamma0)"] = cosine_stats(base, h_g0)
            report["r34"]["||r2 - r2_gamma0||_mean"] = float(
                (base.float() - h_g0.float()).norm(dim=-1).mean()
            )
        logger.info("R3.4 %s", json.dumps(report["r34"], indent=2))

    # ---- R3.5 shuffle EEG (same prior seed as R3.3 → same noise; EEG globally permuted) ----
    if "r35" not in skip:
        logger.info("=== R3.5 shuffle EEG condition (seed=%d, shuffle_seed=%d) ===", args.seed, args.seed + 999)
        h_sh_r1 = batch_sample(
            model_r1,
            z_e,
            f_e,
            scheduler,
            args.batch_size,
            args.prior_steps,
            args.prior_guidance,
            args.seed,
            device,
            shuffle_eeg=True,
            shuffle_seed=args.seed + 999,
            desc="r1_shuffle",
        )
        h_sh_r2 = batch_sample(
            model_r2,
            z_e,
            f_e,
            scheduler,
            args.batch_size,
            args.prior_steps,
            args.prior_guidance,
            args.seed,
            device,
            shuffle_eeg=True,
            shuffle_seed=args.seed + 999,
            desc="r2_shuffle",
        )
        torch.save(
            {"h": h_sh_r1, "keys": keys, "subjects": subs},
            os.path.join(out_dir, "pred_r1_shuffle.pt"),
        )
        torch.save(
            {"h": h_sh_r2, "keys": keys, "subjects": subs},
            os.path.join(out_dir, "pred_r2_shuffle.pt"),
        )
        report["r35"] = {
            "note": "EEG globally shuffled; sampling seed identical to R3.3",
            "r1_shuffle_cos": cosine_stats(h_sh_r1, z_i),
            "r2_shuffle_cos": cosine_stats(h_sh_r2, z_i),
            "r1_shuffle_2way": two_way_ident(h_sh_r1, z_i),
            "r2_shuffle_2way": two_way_ident(h_sh_r2, z_i),
        }
        if "r1" in pred_cache:
            m = report.get("r33", {}).get("r1_cos", {}).get("mean")
            s = report["r35"]["r1_shuffle_cos"]["mean"]
            report["r35"]["r1_drop_vs_matched"] = {
                "matched_cos_mean": m,
                "shuffled_cos_mean": s,
                "delta": None if m is None else float(s - m),
            }
        if "r2" in pred_cache:
            m = report.get("r33", {}).get("r2_cos", {}).get("mean")
            s = report["r35"]["r2_shuffle_cos"]["mean"]
            report["r35"]["r2_drop_vs_matched"] = {
                "matched_cos_mean": m,
                "shuffled_cos_mean": s,
                "delta": None if m is None else float(s - m),
            }
        logger.info("R3.5 %s", json.dumps(report["r35"], indent=2))

    # ---- R3.6 GT CLIP → IP-Adapter upper bound ----
    if "r36" not in skip and args.run_sdxl:
        logger.info("=== R3.6 GT CLIP embeds → SDXL (upper bound) ===")
        try:
            from recon_sdxl_generator import Generator4Embeds
        except ImportError:
            from models.recon_sdxl_pipeline import Generator4Embeds
        from PIL import Image
        from torchvision import transforms

        n36 = min(args.r36_max, z_i.shape[0])
        gen = Generator4Embeds(
            num_inference_steps=args.sdxl_steps,
            device=str(device),
            sdxl_path=args.sdxl_path,
            ip_adapter_repo=args.ip_adapter_repo,
        )
        g = torch.Generator(device=device).manual_seed(args.seed)
        img_out = os.path.join(out_dir, "r36_gt_clip_images")
        os.makedirs(img_out, exist_ok=True)
        to_tensor = transforms.Compose(
            [transforms.Resize((256, 256)), transforms.ToTensor()]
        )
        recons = []
        for i in tqdm.tqdm(range(n36), desc="r36_gt"):
            emb = z_i[i : i + 1].reshape(1, 1024)
            pil = gen.generate(emb, text_prompt="", generator=g)
            safe = str(keys[i]).replace("/", "__").replace("\\", "__")
            pil.save(os.path.join(img_out, "{:04d}_{}.png".format(i, safe)))
            recons.append(to_tensor(pil))
        torch.save(
            {"keys": keys[:n36], "recons": torch.stack(recons, 0), "z_i": z_i[:n36]},
            os.path.join(out_dir, "r36_gt_clip.pt"),
        )
        report["r36"] = {"n": n36, "img_dir": img_out, "note": "GT CLIP→IP-Adapter; run metrics separately"}
        logger.info("R3.6 saved %d images to %s", n36, img_out)
    elif "r36" not in skip:
        report["r36"] = {
            "skipped": True,
            "reason": "pass --run_sdxl to decode GT CLIP embeds",
        }

    report["how_to_read"] = {
        "r31": "If r_t_mean << 0.05, temporal residual is tiny vs Z_E despite nonzero gamma; "
        "if r_t ~ O(0.1–1), temporal branch is material. Watch ||Z_T|| not only gamma.",
        "r32": "If mean_abs_delta_window≈0 and n_unique_argmax_tokens≈1, attention is near-static "
        "(not diffusion-step dynamic scheduling).",
        "r33": "cos(pred,Z_I) near 0 and 2-way≈0.5 ⇒ prior barely maps EEG→image semantics.",
        "r34": "If cos(r2,r2_gamma0)≈1 and cos-to-Z_I almost unchanged, gamma branch is unused at inference.",
        "r35": "Matched−shuffled cos drop should be large if prior depends on EEG; near-zero drop ⇒ ignoring EEG.",
        "r36": "GT CLIP→IP-Adapter upper bound; if this is also weak, bottleneck is generator/protocol not prior.",
        "scale": "||Z_I||≈1 vs ||eps||≈√1024≈32; DALL-E2 recommends image_embed_scale=√d (ATM does not).",
    }

    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("DONE %s", out_dir)
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
