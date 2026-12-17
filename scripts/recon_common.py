"""Shared helpers for LVBP reconstruction experiments (Exp-R4+).

Stable seeding, concept/image IDs, train/val split manifests, DDPM scheduler
factory, semantic identification metrics, checkpoint schema.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# IDs
# ---------------------------------------------------------------------------

def normalize_image_id(key: str) -> str:
    return str(key).replace("\\", "/").lstrip("/")


def concept_from_image_id(image_id: str) -> str:
    """THINGS path: test_images/00001_aircraft_carrier/aircraft_carrier_06s.jpg -> aircraft_carrier.

    Only parse from path structure; never invent labels.
    """
    parts = normalize_image_id(image_id).split("/")
    folder = parts[-2] if len(parts) >= 2 else parts[-1]
    m = re.match(r"^\d+_(.+)$", folder)
    return m.group(1) if m else folder


# ---------------------------------------------------------------------------
# Stable seeds (not Python hash())
# ---------------------------------------------------------------------------

def stable_u32(*parts) -> int:
    msg = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.md5(msg).hexdigest()
    return int(digest[:8], 16)


def prior_seed(base_seed: int, subject_id, image_id: str) -> int:
    return stable_u32("prior", base_seed, subject_id, normalize_image_id(image_id))


def sdxl_seed(base_seed: int, subject_id, image_id: str) -> int:
    return stable_u32("sdxl", base_seed, subject_id, normalize_image_id(image_id))


def make_generator(device, seed: int) -> torch.Generator:
    if isinstance(device, str):
        device = torch.device(device)
    if device.type == "cuda":
        g = torch.Generator(device=device)
    else:
        g = torch.Generator()
    g.manual_seed(int(seed) & 0xFFFFFFFF)
    return g


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

def build_ddpm_scheduler(
    num_train_timesteps: int = 1000,
    prediction_type: str = "epsilon",
    clip_sample: bool = False,
):
    try:
        from diffusers.schedulers import DDPMScheduler

        return DDPMScheduler(
            num_train_timesteps=num_train_timesteps,
            prediction_type=prediction_type,
            clip_sample=clip_sample,
        )
    except Exception:
        return None


class SimpleDDPM:
    """Minimal DDPM if diffusers missing. clip_sample ignored (no clipping)."""

    def __init__(self, num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02,
                 prediction_type="epsilon", clip_sample=False):
        self.num_train_timesteps = num_train_timesteps
        self.config = type("C", (), {
            "num_train_timesteps": num_train_timesteps,
            "prediction_type": prediction_type,
            "clip_sample": clip_sample,
        })()
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def add_noise(self, original, noise, timesteps):
        device = original.device
        ac = self.alphas_cumprod.to(device)
        a = ac[timesteps].view(-1, *([1] * (original.dim() - 1)))
        return a.sqrt() * original + (1.0 - a).sqrt() * noise

    def set_timesteps(self, num_inference_steps, device=None):
        self.num_inference_steps = num_inference_steps
        step = self.num_train_timesteps // num_inference_steps
        self.timesteps = torch.arange(
            0, self.num_train_timesteps, step, device=device
        ).flip(0)

    def step(self, model_output, timestep, sample, generator=None, variance_noise=None):
        t = int(timestep)
        ac = self.alphas_cumprod.to(sample.device)
        alpha_bar = ac[t]
        alpha_bar_prev = ac[t - 1] if t > 0 else torch.tensor(1.0, device=sample.device)
        pred_x0 = (sample - (1.0 - alpha_bar).sqrt() * model_output) / alpha_bar.sqrt().clamp_min(1e-8)
        mean = alpha_bar_prev.sqrt() * pred_x0 + (1.0 - alpha_bar_prev).sqrt() * model_output
        if t == 0:
            return type("O", (), {"prev_sample": mean})()
        if variance_noise is None:
            noise = torch.randn(
                sample.shape, generator=generator, device=sample.device, dtype=sample.dtype
            )
        else:
            noise = variance_noise
        var = ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar).clamp_min(1e-8)) * (
            1.0 - alpha_bar / alpha_bar_prev.clamp_min(1e-8)
        )
        prev = mean + var.clamp_min(0).sqrt() * noise
        return type("O", (), {"prev_sample": prev})()


def get_scheduler(num_train_timesteps=1000, prediction_type="epsilon", clip_sample=False):
    sched = build_ddpm_scheduler(num_train_timesteps, prediction_type, clip_sample)
    if sched is None:
        return SimpleDDPM(
            num_train_timesteps=num_train_timesteps,
            prediction_type=prediction_type,
            clip_sample=clip_sample,
        )
    return sched


# ---------------------------------------------------------------------------
# Split by concept (preferred) or image_id
# ---------------------------------------------------------------------------

def build_group_split(
    group_ids: Sequence[str],
    val_ratio: float = 0.05,
    seed: int = 21,
) -> Tuple[List[int], List[int], Dict]:
    """Group-disjoint train/val indices. Returns tr_idx, val_idx, meta."""
    from collections import defaultdict

    groups = sorted(set(group_ids))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(groups), generator=g).tolist()
    n_val_g = max(1, int(round(len(groups) * val_ratio)))
    val_groups = set(groups[i] for i in perm[:n_val_g])
    train_groups = set(groups[i] for i in perm[n_val_g:])
    tr_idx, val_idx = [], []
    for i, gid in enumerate(group_ids):
        if gid in val_groups:
            val_idx.append(i)
        else:
            tr_idx.append(i)
    meta = {
        "seed": seed,
        "val_ratio": val_ratio,
        "n_groups": len(groups),
        "n_val_groups": len(val_groups),
        "n_train_groups": len(train_groups),
        "n_train_samples": len(tr_idx),
        "n_val_samples": len(val_idx),
        "group_overlap": len(train_groups & val_groups),
    }
    return tr_idx, val_idx, meta


def save_split_manifest(path: str, payload: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_split_manifest(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Semantic metrics on embeddings (within a pool; no cross-subject same-image negs
# when caller passes per-subject pools)
# ---------------------------------------------------------------------------

def cosine_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    return (p * t).sum(dim=-1)


def two_way_ident_torch(pred: torch.Tensor, target: torch.Tensor, seed: int = 0) -> float:
    """2-way: for each i, cos(p_i,t_i) > cos(p_i,t_j) for random j!=i."""
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    n = p.shape[0]
    if n < 2:
        return float("nan")
    sim = p @ t.T
    g = torch.Generator().manual_seed(seed)
    correct = 0
    for i in range(n):
        j = torch.randint(0, n - 1, (1,), generator=g).item()
        if j >= i:
            j += 1
        correct += int(sim[i, i] > sim[i, j])
    return correct / n


def retrieval_topk(pred: torch.Tensor, target: torch.Tensor, ks=(1, 5)) -> Dict[str, float]:
    """Retrieve true target among all targets by cosine (pred_i vs all targets)."""
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    sim = p @ t.T  # N,N
    n = sim.shape[0]
    ranks = sim.argsort(dim=-1, descending=True)
    out = {}
    for k in ks:
        hit = 0
        for i in range(n):
            top = ranks[i, :k].tolist()
            hit += int(i in top)
        out["top{}".format(k)] = hit / max(n, 1)
    return out


def semantic_report(pred: torch.Tensor, target: torch.Tensor, seed: int = 0) -> dict:
    cos = cosine_per_sample(pred, target)
    rep = {
        "cos_mean": float(cos.mean()),
        "cos_std": float(cos.std()) if cos.numel() > 1 else 0.0,
        "cos_median": float(cos.median()),
        "two_way": two_way_ident_torch(pred, target, seed=seed),
        "n": int(pred.shape[0]),
        "pred_norm_mean": float(pred.float().norm(dim=-1).mean()),
        "target_norm_mean": float(target.float().norm(dim=-1).mean()),
    }
    rep.update(retrieval_topk(pred, target, ks=(1, 5)))
    return rep


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

DEFAULT_CKPT_COMPAT = {
    "image_embed_scale": 1.0,
    "clip_sample": True,  # old DDPMScheduler() default
    "prediction_type": "epsilon",
    "mode": "r1",
}


def pack_checkpoint(model, meta: dict) -> dict:
    """meta should include mode, image_embed_scale, scheduler, split_id, seeds, feature_dir, epoch."""
    out = {"model": model.state_dict()}
    out.update(meta)
    return out


def load_checkpoint_meta(blob: dict) -> dict:
    meta = dict(DEFAULT_CKPT_COMPAT)
    for k in (
        "mode", "image_embed_scale", "clip_sample", "prediction_type",
        "epoch", "val_mse", "val_cos", "split_manifest", "seed",
        "feature_dir", "eeg_ckpt_root", "cfg_drop", "num_train_timesteps",
    ):
        if k in blob:
            meta[k] = blob[k]
    if "image_embed_scale" not in blob:
        meta["_compat_warning"] = (
            "old checkpoint: assuming image_embed_scale=1.0, clip_sample=True"
        )
    return meta
