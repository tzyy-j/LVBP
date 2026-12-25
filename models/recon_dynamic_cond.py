"""R12: Global CLIP head (R8.2) + local window residual (static / dynamic).

Z_E  [B,1024]  Stage1 cached global EEG  → Global Head → h_g
F_E  [B,6,25,10] → R10 local encode → F'_E [B,6,512]
h_t  = h_g + γ_t · h_{L,t}   (IP-Adapter condition; L2 at generate time)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.recon_prior import sinusoidal_time_embed
from models.recon_temporal import (
    GlobalLocalTemporalTransformer,
    MLPFromZE,
)

# SDXL-Turbo 4-step trailing-style discrete timesteps (matches common Turbo schedules).
DEFAULT_TURBO_TIMESTEPS = (999, 749, 499, 249)

R12_MODES = ("r12_1", "r12_2", "r12_3", "r12_4a", "r12_4b")
# R13.2–R13.5 reuse the same h_g + residual architecture; EEG already CLIP-aligned.
R13_MODES = ("r13_2", "r13_3", "r13_4", "r13_5a", "r13_5b")
R13_TO_ARCH = {
    "r13_2": "r12_1",   # global Z_E → light proj → IP cond
    "r13_3": "r12_2",   # + static 6-window residual
    "r13_4": "r12_3",   # + timestep-dynamic residual
    "r13_5a": "r12_4a", # γ≡0 ablation of R13.4
    "r13_5b": "r12_4b", # static query (no t) ablation
}


def softplus_inv(y: float, eps: float = 1e-8) -> float:
    """Inverse of softplus: softplus(x)=y ⇒ x = log(expm1(y))."""
    y = max(float(y), eps)
    return math.log(math.expm1(y))


def normalize_r12_mode(mode: str) -> str:
    m = mode.lower().replace("-", "_").strip()
    aliases = {
        "r12.1": "r12_1",
        "r12.2": "r12_2",
        "r12.3": "r12_3",
        "r12.4a": "r12_4a",
        "r12.4_a": "r12_4a",
        "r12.4b": "r12_4b",
        "r12.4_b": "r12_4b",
        "global": "r12_1",
        "static": "r12_2",
        "dynamic": "r12_3",
    }
    m = aliases.get(m, m)
    if m not in R12_MODES:
        raise ValueError("unknown R12 mode {!r}; expected {}".format(mode, R12_MODES))
    return m


def normalize_r13_mode(mode: str) -> str:
    m = mode.lower().replace("-", "_").strip()
    aliases = {
        "r13.2": "r13_2",
        "r13.3": "r13_3",
        "r13.4": "r13_4",
        "r13.5a": "r13_5a",
        "r13.5_a": "r13_5a",
        "r13.5b": "r13_5b",
        "r13.5_b": "r13_5b",
        "global": "r13_2",
        "static": "r13_3",
        "dynamic": "r13_4",
    }
    m = aliases.get(m, m)
    if m not in R13_MODES:
        raise ValueError("unknown R13 mode {!r}; expected {}".format(mode, R13_MODES))
    return m


def r13_arch_mode(mode: str) -> str:
    """Map R13 experiment id → shared DynamicCond architecture mode."""
    return R13_TO_ARCH[normalize_r13_mode(mode)]


def default_turbo_timesteps(num_steps: int = 4) -> Tuple[int, ...]:
    if num_steps == 4:
        return DEFAULT_TURBO_TIMESTEPS
    # trailing spacing over [0, 999]
    out = []
    for i in range(num_steps):
        t = int(round(999 - i * (1000.0 / num_steps)))
        out.append(max(0, min(999, t)))
    return tuple(out)


class DynamicCond(nn.Module):
    """Local residual from F'_E [B,6,512] → h_L [B,1024], with γ.

    modes
    -----
    static      : learnable query / score (no t) — R12.2
    dynamic     : Q from TimeEmbed(t) — R12.3
    static_query: same weights as dynamic but Q is a learnable vector (ignore t) — R12.4-B
    """

    def __init__(
        self,
        dim: int = 512,
        out_dim: int = 1024,
        time_dim: int = 128,
        n_heads: int = 4,
        gamma_init: float = 0.01,
        mode: str = "dynamic",
    ):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.time_dim = time_dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        mode = mode.lower()
        if mode not in ("static", "dynamic", "static_query"):
            raise ValueError(mode)
        self.attn_mode = mode

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.w_q = nn.Linear(dim, dim)
        self.w_k = nn.Linear(dim, dim)
        self.w_v = nn.Linear(dim, dim)
        self.w_o = nn.Linear(dim, out_dim)

        # static path: content-based scores (R12.2)
        self.static_score = nn.Linear(dim, 1)
        self.static_out = nn.Linear(dim, out_dim)

        # R12.4-B: fixed query (same dim as e_t pathway)
        self.static_query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.static_query, std=0.02)

        self.gamma_mlp = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, 1),
        )
        # softplus(gamma_scale) ≈ gamma_init (NOT raw gamma_init — softplus(0.01)≈0.70)
        self.gamma_scale = nn.Parameter(
            torch.tensor([softplus_inv(gamma_init)])
        )
        # static path uses γ directly (no softplus)
        self.static_gamma = nn.Parameter(torch.tensor([float(gamma_init)]))

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) long/float scheduler timesteps
        return self.time_mlp(sinusoidal_time_embed(t.float(), self.time_dim))

    def _attn(self, q: torch.Tensor, f_prime: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """q: (B,1,D), f_prime: (B,6,D) → pooled (B,D), attn (B,6)."""
        B, n, d = f_prime.shape
        k = self.w_k(f_prime)
        v = self.w_v(f_prime)
        qh = self.w_q(q).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        kh = k.view(B, n, self.n_heads, self.head_dim).transpose(1, 2)
        vh = v.view(B, n, self.n_heads, self.head_dim).transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        logits = (qh @ kh.transpose(-2, -1)) * scale  # B,H,1,6
        attn = torch.softmax(logits, dim=-1)
        out = (attn @ vh).transpose(1, 2).reshape(B, 1, d).squeeze(1)
        attn_mean = attn.mean(dim=1).squeeze(1)  # B,6
        return out, attn_mean

    def forward(
        self,
        f_prime: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        force_gamma0: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns h_L (B,1024), gamma (B,1), attn (B,6)."""
        B = f_prime.shape[0]
        device = f_prime.device

        if self.attn_mode == "static":
            logits = self.static_score(f_prime).squeeze(-1)
            attn = torch.softmax(logits, dim=-1)
            pooled = (f_prime * attn.unsqueeze(-1)).sum(dim=1)
            h_l = self.static_out(pooled)
            gamma = self.static_gamma.view(1, 1).expand(B, 1).to(dtype=h_l.dtype)
            e_t = None
        else:
            if self.attn_mode == "dynamic":
                if t is None:
                    raise ValueError("dynamic mode requires scheduler timesteps t")
                if t.ndim == 0:
                    t = t.expand(B)
                elif t.shape[0] == 1 and B > 1:
                    t = t.expand(B)
                e_t = self._time_embed(t.to(device))
                q = e_t.unsqueeze(1)
            else:  # static_query — ignore t for Q
                if t is not None:
                    # still compute e_t for gamma_mlp diversity ablations optional;
                    # R12.4-B: gamma from static path scale, Q fixed
                    pass
                q = self.static_query.expand(B, -1, -1)
                e_t = q.squeeze(1)

            pooled, attn = self._attn(q, f_prime)
            h_l = self.w_o(pooled)
            if self.attn_mode == "dynamic":
                # γ_t = σ(MLP_γ(e_t)) * softplus(scale)  — scale keeps early gradient
                gate = torch.sigmoid(self.gamma_mlp(e_t))  # B,1
                scale = F.softplus(self.gamma_scale)
                gamma = gate * scale
            else:
                gamma = self.static_gamma.view(1, 1).expand(B, 1).to(dtype=h_l.dtype)

        if force_gamma0:
            gamma = torch.zeros_like(gamma)
        return h_l, gamma, attn


class R12Model(nn.Module):
    """Unified R12.1–R12.4 wrapper."""

    def __init__(
        self,
        mode: str = "r12_3",
        gamma_init: float = 0.01,
        freeze_global: bool = True,
        freeze_local_encoder: bool = True,
    ):
        super().__init__()
        self.mode = normalize_r12_mode(mode)
        self.global_head = MLPFromZE(dim=1024, hidden=2048, l2_out=False)
        # R10-A backbone: only used for F'_E via encode(); CLS unused for h_g
        self.local_backbone = GlobalLocalTemporalTransformer(
            fuse_mode="global", l2_out=False
        )
        if self.mode == "r12_1":
            self.cond = None
        elif self.mode == "r12_2":
            self.cond = DynamicCond(mode="static", gamma_init=gamma_init)
        elif self.mode == "r12_3":
            self.cond = DynamicCond(mode="dynamic", gamma_init=gamma_init)
        elif self.mode == "r12_4a":
            # full dynamic net; force γ=0 at forward
            self.cond = DynamicCond(mode="dynamic", gamma_init=gamma_init)
        else:  # r12_4b
            self.cond = DynamicCond(mode="static_query", gamma_init=gamma_init)

        if freeze_global:
            for p in self.global_head.parameters():
                p.requires_grad = False
        if freeze_local_encoder:
            for p in self.local_backbone.parameters():
                p.requires_grad = False

    @property
    def force_gamma0(self) -> bool:
        return self.mode == "r12_4a"

    def load_global_from_r8(self, ckpt_path: str) -> None:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        # MLPFromZE / R8 keys are net.*
        head_sd = {}
        for k, v in sd.items():
            if k.startswith("net."):
                head_sd[k] = v
            elif k.startswith("mlp.net."):
                head_sd[k[len("mlp.") :]] = v
        if not head_sd:
            raise KeyError("no net.* weights in {}".format(ckpt_path))
        self.global_head.load_state_dict(head_sd, strict=True)

    def load_local_from_r10(self, ckpt_path: str) -> None:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        # tolerate fuse head mismatch; we only need encoder/transformer
        missing, unexpected = self.local_backbone.load_state_dict(sd, strict=False)
        # filter to only warn on encoder parts
        bad = [m for m in missing if not m.startswith("fuse.")]
        if bad:
            raise RuntimeError("failed loading R10 local backbone: missing {}".format(bad[:8]))

    def encode_local(self, f_e: torch.Tensor) -> torch.Tensor:
        _z_cls, f_prime = self.local_backbone.encode(f_e)
        return f_prime

    def global_embed(self, z_e: torch.Tensor) -> torch.Tensor:
        h_g, _ = self.global_head(z_e)
        return h_g

    def fuse_cached(
        self,
        h_g: torch.Tensor,
        f_prime: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        return_aux: bool = True,
    ):
        """Per-step fuse using cached h_g / F'_E (no re-run of R10 backbone)."""
        aux: Dict = {
            "h_g": h_g,
            "h_l": None,
            "gamma": None,
            "attn": None,
            "f_prime": f_prime,
            "mode": self.mode,
        }
        if self.mode == "r12_1" or self.cond is None:
            if return_aux:
                return h_g, aux
            return h_g
        if f_prime is None:
            raise ValueError("{} requires cached f_prime".format(self.mode))
        need_t = self.cond.attn_mode == "dynamic"
        if need_t and t is None:
            raise ValueError("R12.3/4a require scheduler timestep t")
        h_l, gamma, attn = self.cond(
            f_prime, t=t, force_gamma0=self.force_gamma0
        )
        if gamma.ndim == 1:
            gamma = gamma.unsqueeze(-1)
        h_t = h_g + gamma * h_l
        aux.update(
            {
                "h_l": h_l,
                "gamma": gamma,
                "attn": attn,
                "residual_norm": (gamma * h_l).norm(dim=-1),
                "h_g_norm": h_g.norm(dim=-1),
            }
        )
        if return_aux:
            return h_t, aux
        return h_t

    def forward(
        self,
        z_e: torch.Tensor,
        f_e: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        return_aux: bool = True,
    ):
        h_g = self.global_embed(z_e)
        if self.mode == "r12_1" or self.cond is None:
            return self.fuse_cached(h_g, None, t=None, return_aux=return_aux)
        if f_e is None:
            raise ValueError("{} requires f_e".format(self.mode))
        f_prime = self.encode_local(f_e)
        return self.fuse_cached(h_g, f_prime, t=t, return_aux=return_aux)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def build_r12_model(
    mode: str,
    gamma_init: float = 0.01,
    freeze_global: bool = True,
    freeze_local_encoder: bool = True,
) -> R12Model:
    return R12Model(
        mode=mode,
        gamma_init=gamma_init,
        freeze_global=freeze_global,
        freeze_local_encoder=freeze_local_encoder,
    )


def build_r13_model(
    mode: str,
    gamma_init: float = 0.01,
    freeze_global: bool = True,
    freeze_local_encoder: bool = True,
) -> R12Model:
    """R13.2–R13.5: same modules as R12; Z_E already in CLIP space (no R8 bridge)."""
    r13 = normalize_r13_mode(mode)
    model = R12Model(
        mode=r13_arch_mode(r13),
        gamma_init=gamma_init,
        freeze_global=freeze_global,
        freeze_local_encoder=freeze_local_encoder,
    )
    model.r13_mode = r13  # type: ignore[attr-defined]
    return model


def pack_ip_adapter_embeds(h: torch.Tensor, device=None, dtype=None) -> torch.Tensor:
    """(B,1024) or (1024,) → (B,1,1024) L2-normalized for IP-Adapter."""
    emb = h
    if device is not None or dtype is not None:
        emb = emb.to(device=device or emb.device, dtype=dtype or emb.dtype)
    if emb.ndim == 1:
        emb = emb.unsqueeze(0)
    emb = F.normalize(emb.float(), dim=-1).to(dtype=dtype or emb.dtype)
    if emb.ndim == 2:
        emb = emb.unsqueeze(1)
    return emb.contiguous()
