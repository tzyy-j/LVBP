"""R14 models (independent of R12/R13 runtime paths).

R14-1A/B/C: local-token retention variants of GlobalLocalTemporalTransformer
R14-A: Spatial (25) + learnable temporal filters → Z_E (+ optional F_T bank)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.recon_temporal import CLIPHead, FuseToCLIP, WindowLocalEncoder


R14_1_MODES = ("r14_1a", "r14_1b", "r14_1c")


def softplus_inv(y: float, eps: float = 1e-6) -> float:
    y = max(float(y), eps)
    return math.log(math.expm1(y))


class R14_1A_Transformer(nn.Module):
    """Baseline = current R10 GlobalLocalTemporalTransformer encode path.

    encode: tokens0 = WindowEnc(F_E)
            [CLS; tokens0]+pos → Transformer → z_e, x_loc
            f_prime = tokens0 + x_loc
    """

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
        self.mode = "r14_1a"
        self.dim = dim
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

    def encode(self, f_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens0 = self.encoder(f_e)  # B,6,D
        B = tokens0.shape[0]
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, tokens0], dim=1) + self.pos
        x = self.transformer(x)
        z_e = x[:, 0]
        f_prime = tokens0 + x[:, 1:]
        return z_e, f_prime, tokens0

    def forward(self, f_e: torch.Tensor, z_e_unused: Optional[torch.Tensor] = None):
        z_e, f_prime, tokens0 = self.encode(f_e)
        pred = self.fuse(z_e, f_prime)
        return pred, {"z_e": z_e, "f_prime": f_prime, "tokens0": tokens0}


class R14_1B_LocalBypass(nn.Module):
    """Local tokens bypass Transformer; CLS aggregates via Cross-Attention only.

    F'_i = F_i  (no mutual Self-Attention rewrite)
    Z_E  = CrossAttn(Q=CLS, K=V=F)
    """

    def __init__(
        self,
        dim=512,
        n_heads=8,
        dropout=0.1,
        fuse_mode: str = "global",
        l2_out: bool = False,
    ):
        super().__init__()
        self.mode = "r14_1b"
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.encoder = WindowLocalEncoder(dim=dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.cls, std=0.02)
        self.pos_loc = nn.Parameter(torch.zeros(1, 6, dim))
        nn.init.normal_(self.pos_loc, std=0.02)
        self.w_q = nn.Linear(dim, dim)
        self.w_k = nn.Linear(dim, dim)
        self.w_v = nn.Linear(dim, dim)
        self.w_o = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.fuse = FuseToCLIP(dim=dim, mode=fuse_mode, l2_out=l2_out)

    def encode(self, f_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens0 = self.encoder(f_e)  # B,6,D
        B = tokens0.shape[0]
        # local bypass — content unchanged (pos only for attn keys)
        f_prime = tokens0
        kv = self.norm_kv(tokens0 + self.pos_loc)
        q = self.norm_q(self.cls.expand(B, -1, -1))
        qh = self.w_q(q).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        kh = self.w_k(kv).view(B, 6, self.n_heads, self.head_dim).transpose(1, 2)
        vh = self.w_v(kv).view(B, 6, self.n_heads, self.head_dim).transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.softmax((qh @ kh.transpose(-2, -1)) * scale, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ vh).transpose(1, 2).reshape(B, 1, self.dim)
        z_e = self.w_o(out).squeeze(1)
        return z_e, f_prime, tokens0

    def forward(self, f_e: torch.Tensor, z_e_unused: Optional[torch.Tensor] = None):
        z_e, f_prime, tokens0 = self.encode(f_e)
        pred = self.fuse(z_e, f_prime)
        return pred, {"z_e": z_e, "f_prime": f_prime, "tokens0": tokens0}


class R14_1C_ResidualAlpha(nn.Module):
    """Local tokens: F' = F + α · Transformer_local(F); α softplus-small init.

    CLS still runs through full Transformer with locals (for global context),
    but local outputs are residual-gated so α→0 recovers pure local tokens.
    """

    def __init__(
        self,
        dim=512,
        n_layers=2,
        n_heads=8,
        dropout=0.1,
        fuse_mode: str = "global",
        l2_out: bool = False,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.mode = "r14_1c"
        self.dim = dim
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
        # softplus(alpha_raw) ≈ alpha_init
        self.alpha_raw = nn.Parameter(torch.tensor([softplus_inv(alpha_init)]))
        self.fuse = FuseToCLIP(dim=dim, mode=fuse_mode, l2_out=l2_out)

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.alpha_raw)

    def encode(self, f_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens0 = self.encoder(f_e)
        B = tokens0.shape[0]
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, tokens0], dim=1) + self.pos
        x = self.transformer(x)
        z_e = x[:, 0]
        # F' = F + α * Transformer_local
        f_prime = tokens0 + self.alpha.to(dtype=tokens0.dtype) * x[:, 1:]
        return z_e, f_prime, tokens0

    def forward(self, f_e: torch.Tensor, z_e_unused: Optional[torch.Tensor] = None):
        z_e, f_prime, tokens0 = self.encode(f_e)
        pred = self.fuse(z_e, f_prime)
        return pred, {
            "z_e": z_e,
            "f_prime": f_prime,
            "tokens0": tokens0,
            "alpha": float(self.alpha.detach().cpu()),
        }


def build_r14_1(mode: str, **kwargs) -> nn.Module:
    m = mode.lower().replace("-", "_").replace(".", "_")
    aliases = {"r14_1_a": "r14_1a", "r14_1_b": "r14_1b", "r14_1_c": "r14_1c"}
    m = aliases.get(m, m)
    if m == "r14_1a":
        return R14_1A_Transformer(**kwargs)
    if m == "r14_1b":
        return R14_1B_LocalBypass(**kwargs)
    if m == "r14_1c":
        return R14_1C_ResidualAlpha(**kwargs)
    raise ValueError("unknown R14-1 mode {!r}".format(mode))


@torch.no_grad()
def local_token_diagnostics(tokens0: torch.Tensor, f_prime: torch.Tensor) -> Dict[str, float]:
    """Mean off-diag cos among F', and mean cos(F'_i, F_i)."""
    t0 = F.normalize(tokens0.float(), dim=-1)
    fp = F.normalize(f_prime.float(), dim=-1)
    # B,6,6
    sim = torch.einsum("bnd,bmd->bnm", fp, fp)
    B, n, _ = fp.shape
    off = []
    for i in range(n):
        for j in range(i + 1, n):
            off.append(sim[:, i, j].mean())
    self_cos = (fp * t0).sum(-1).mean()
    return {
        "local_offdiag_cos": float(torch.stack(off).mean().cpu()) if off else 0.0,
        "local_self_cos": float(self_cos.cpu()),
    }


# ---------------------------------------------------------------------------
# R14-A: spatial + temporal filters
# ---------------------------------------------------------------------------


class TemporalFilterEncoder(nn.Module):
    """R14-A encoder front-end.

    X (B,63,250)
      → SpatialConv 25 filters → (B,25,250)
      → n independent temporal Conv1d (depthwise over time, shared across spatial
        via grouping OR n parallel 25→C banks)
      → F_T (B,n,d)  retained (NOT averaged away)
      → Z_E = mean-pool over n then Linear → 1024
    """

    def __init__(
        self,
        n_ch: int = 63,
        n_spatial: int = 25,
        n_temporal: int = 6,
        temporal_len: int = 250,
        temp_kernel: int = 25,
        temp_out_ch: int = 16,
        z_dim: int = 1024,
    ):
        super().__init__()
        self.n_temporal = n_temporal
        self.n_spatial = n_spatial
        self.temp_out_ch = temp_out_ch
        self.spatial = nn.Sequential(
            nn.Conv2d(1, n_spatial, kernel_size=(n_ch, 1), bias=False),
            nn.BatchNorm2d(n_spatial),
        )
        # n independent temporal banks: each Conv1d(25 → temp_out_ch)
        pad = temp_kernel // 2
        self.temp_banks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(n_spatial, temp_out_ch, kernel_size=temp_kernel, padding=pad),
                    nn.ELU(),
                    nn.AdaptiveAvgPool1d(1),
                )
                for _ in range(n_temporal)
            ]
        )
        self.token_dim = temp_out_ch
        self.proj_z = nn.Sequential(
            nn.Linear(n_temporal * temp_out_ch, z_dim),
            nn.ELU(),
            nn.Linear(z_dim, z_dim),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns Z_E (B,1024), F_T (B,n,d) with d=temp_out_ch."""
        # x: B,C,T
        h = self.spatial(x[:, None]).squeeze(2)  # B,25,T
        toks = []
        for bank in self.temp_banks:
            y = bank(h).squeeze(-1)  # B, temp_out_ch
            toks.append(y)
        f_t = torch.stack(toks, dim=1)  # B,n,d
        z_e = self.proj_z(f_t.reshape(f_t.shape[0], -1))
        return z_e, f_t

    def forward(self, x: torch.Tensor):
        z_e, f_t = self.encode(x)
        return z_e, {"z_e": z_e, "f_t": f_t}


class R14AG_Model(nn.Module):
    """R14-A-G: TemporalFilterEncoder + MLP to IP/CLIP space (1024)."""

    def __init__(self, n_temporal: int = 6, l2_out: bool = False, **enc_kwargs):
        super().__init__()
        self.encoder = TemporalFilterEncoder(n_temporal=n_temporal, **enc_kwargs)
        self.head = CLIPHead(in_dim=1024, hidden=2048, out_dim=1024, l2_out=l2_out)

    def forward(self, x: torch.Tensor):
        z_e, aux = self.encoder(x)
        pred = self.head(z_e)
        aux = dict(aux)
        aux["pred"] = pred
        return pred, aux
