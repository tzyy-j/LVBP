"""Temporal window interaction modules for Exp-R9 / R10 / R11 (no diffusion prior).

R9   GlobalTemporalTransformer     — CLS only → CLIP head
R10  GlobalLocalTemporalTransformer — CLS + 6 window tokens (residual)
R11  GlobalLocalTemporalConv        — Conv1d over windows + CLS pool
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class WindowLocalEncoder(nn.Module):
    """F_E (B,6,25,10) → (B,6,512) shared MLP per window."""

    def __init__(self, n_win=6, n_spatial=25, pool_len=10, dim=512):
        super().__init__()
        self.n_win = n_win
        self.in_dim = n_spatial * pool_len
        self.proj = nn.Sequential(
            nn.Linear(self.in_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, f_e: torch.Tensor) -> torch.Tensor:
        B, n, m, k = f_e.shape
        assert n == self.n_win
        x = f_e.reshape(B, n, m * k)
        return self.proj(x)


class CLIPHead(nn.Module):
    """512 → 2048 → 1024 (optional L2)."""

    def __init__(self, in_dim=512, hidden=2048, out_dim=1024, l2_out: bool = False):
        super().__init__()
        self.l2_out = l2_out
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        if self.l2_out:
            y = F.normalize(y, dim=-1)
        return y


class LocalAggregator(nn.Module):
    """Softmax attention over 6 window tokens → Z_L (B, dim)."""

    def __init__(self, dim=512):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, f_prime: torch.Tensor, return_weights: bool = False):
        # f_prime: B,6,D
        logits = self.score(f_prime).squeeze(-1)  # B,6
        alpha = torch.softmax(logits, dim=-1)
        z_l = (f_prime * alpha.unsqueeze(-1)).sum(dim=1)
        if return_weights:
            return z_l, alpha
        return z_l


class FuseToCLIP(nn.Module):
    """R10-A/B/C heads: global / local / fuse → CLIP."""

    def __init__(self, dim=512, mode: str = "global", l2_out: bool = False):
        super().__init__()
        mode = mode.lower()
        if mode not in ("global", "local", "fuse"):
            raise ValueError(mode)
        self.mode = mode
        self.agg = LocalAggregator(dim)
        self.w_l = nn.Linear(dim, dim)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.head = CLIPHead(in_dim=dim, l2_out=l2_out)

    def forward(self, z_e: torch.Tensor, f_prime: torch.Tensor):
        if self.mode == "global":
            z = z_e
        elif self.mode == "local":
            z = self.agg(f_prime)
        else:
            z_l = self.agg(f_prime)
            z = z_e + self.gamma * self.w_l(z_l)
        return self.head(z)


class GlobalTemporalTransformer(nn.Module):
    """R9: [CLS]+6 windows → Transformer → CLS → CLIPHead."""

    def __init__(
        self,
        dim=512,
        n_layers=2,
        n_heads=8,
        dropout=0.1,
        l2_out: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.encoder = WindowLocalEncoder(dim=dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.cls, std=0.02)
        self.pos = nn.Parameter(torch.zeros(1, 7, dim))  # CLS + 6
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = CLIPHead(in_dim=dim, l2_out=l2_out)

    def forward(self, f_e: torch.Tensor, z_e_unused: Optional[torch.Tensor] = None):
        tokens = self.encoder(f_e)  # B,6,D
        B = tokens.shape[0]
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.pos
        x = self.transformer(x)
        return self.head(x[:, 0]), {"z_e": x[:, 0], "f_prime": x[:, 1:]}


class GlobalLocalTemporalTransformer(nn.Module):
    """R10: CLS + 6 windows; residual on window tokens; FuseToCLIP head."""

    def __init__(
        self,
        dim=512,
        n_layers=2,
        n_heads=8,
        dropout=0.1,
        fuse_mode: str = "global",
        l2_out: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.fuse_mode = fuse_mode
        self.encoder = WindowLocalEncoder(dim=dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.cls, std=0.02)
        self.pos = nn.Parameter(torch.zeros(1, 7, dim))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.fuse = FuseToCLIP(dim=dim, mode=fuse_mode, l2_out=l2_out)

    def encode(self, f_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens0 = self.encoder(f_e)  # B,6,D  (local before cross-window)
        B = tokens0.shape[0]
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, tokens0], dim=1) + self.pos
        x = self.transformer(x)
        z_e = x[:, 0]
        # residual: keep own window + cross-window update
        f_prime = tokens0 + x[:, 1:]
        return z_e, f_prime

    def forward(self, f_e: torch.Tensor, z_e_unused: Optional[torch.Tensor] = None):
        z_e, f_prime = self.encode(f_e)
        pred = self.fuse(z_e, f_prime)
        return pred, {"z_e": z_e, "f_prime": f_prime}


class GlobalLocalTemporalConv(nn.Module):
    """R11: Conv1d over 6 windows + CLS via mean-pool; same FuseToCLIP."""

    def __init__(
        self,
        dim=512,
        kernel_size=3,
        fuse_mode: str = "global",
        l2_out: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.encoder = WindowLocalEncoder(dim=dim)
        self.conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.GELU(),
        )
        self.cls_proj = nn.Linear(dim, dim)
        self.fuse = FuseToCLIP(dim=dim, mode=fuse_mode, l2_out=l2_out)

    def encode(self, f_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens0 = self.encoder(f_e)  # B,6,D
        # Conv1d expects B,C,L
        h = tokens0.transpose(1, 2)
        h = self.conv(h).transpose(1, 2)
        f_prime = tokens0 + h
        z_e = self.cls_proj(f_prime.mean(dim=1))
        return z_e, f_prime

    def forward(self, f_e: torch.Tensor, z_e_unused: Optional[torch.Tensor] = None):
        z_e, f_prime = self.encode(f_e)
        pred = self.fuse(z_e, f_prime)
        return pred, {"z_e": z_e, "f_prime": f_prime}


class MLPFromZE(nn.Module):
    """R8: Z_E (1024) → CLIP (same capacity as R4.5)."""

    def __init__(self, dim=1024, hidden=2048, l2_out: bool = False):
        super().__init__()
        self.l2_out = l2_out
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, z_e: torch.Tensor, f_e: Optional[torch.Tensor] = None):
        y = self.net(z_e)
        if self.l2_out:
            y = F.normalize(y, dim=-1)
        return y, {"z_e": z_e, "f_prime": None}


def build_recon_model(mode: str, l2_out: bool = False) -> nn.Module:
    m = mode.lower().replace("-", "_")
    if m in ("r8", "r8_1", "r8_2", "r8_3", "mlp"):
        return MLPFromZE(l2_out=l2_out)
    if m == "r9":
        return GlobalTemporalTransformer(l2_out=l2_out)
    if m in ("r10_a", "r10a"):
        return GlobalLocalTemporalTransformer(fuse_mode="global", l2_out=l2_out)
    if m in ("r10_b", "r10b"):
        return GlobalLocalTemporalTransformer(fuse_mode="local", l2_out=l2_out)
    if m in ("r10_c", "r10c"):
        return GlobalLocalTemporalTransformer(fuse_mode="fuse", l2_out=l2_out)
    if m in ("r10_d", "r10d"):
        # same backbone as R10-A; dual inject is inference-only
        return GlobalLocalTemporalTransformer(fuse_mode="global", l2_out=l2_out)
    if m == "r11":
        return GlobalLocalTemporalConv(fuse_mode="global", l2_out=l2_out)
    raise ValueError("unknown recon mode {!r}".format(mode))


def local_to_clip_proj(f_prime: torch.Tensor, proj: nn.Module) -> torch.Tensor:
    """(B,6,512) → attn-pool → proj → (B,1024)."""
    # simple mean if proj is Linear/CLIPHead expecting (B,512)
    z_l = f_prime.mean(dim=1)
    return proj(z_l)
