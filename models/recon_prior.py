"""Diffusion prior + diffusion-step temporal attention for EEG→image reconstruction.

R1: condition = Z_E only
R2: condition = Z_E + gamma * TemporalAttention(t, F_E)
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.Encoder import EEG_TEMPORAL_WINDOWS, _ms_to_idx


def sinusoidal_time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t: (B,) float/long -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class TimestepMLP(nn.Module):
    def __init__(self, time_dim: int, out_dim: int):
        super().__init__()
        self.time_dim = time_dim
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(sinusoidal_time_embed(t, self.time_dim))


class DiffusionPriorUNet(nn.Module):
    """Port of ATM-style DiffusionPriorUNet (cond_dim = 1024)."""

    def __init__(
        self,
        embed_dim: int = 1024,
        cond_dim: int = 1024,
        hidden_dim=(1024, 512, 256, 128, 64),
        time_embed_dim: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.cond_dim = cond_dim
        self.hidden_dim = list(hidden_dim)
        self.num_layers = len(self.hidden_dim)
        act = nn.SiLU

        self.input_layer = nn.Sequential(
            nn.Linear(embed_dim, self.hidden_dim[0]),
            nn.LayerNorm(self.hidden_dim[0]),
            act(),
        )
        self.encode_time = nn.ModuleList(
            [TimestepMLP(time_embed_dim, self.hidden_dim[i]) for i in range(self.num_layers - 1)]
        )
        self.encode_cond = nn.ModuleList(
            [nn.Linear(cond_dim, self.hidden_dim[i]) for i in range(self.num_layers - 1)]
        )
        self.encode_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_dim[i], self.hidden_dim[i + 1]),
                    nn.LayerNorm(self.hidden_dim[i + 1]),
                    act(),
                    nn.Dropout(dropout),
                )
                for i in range(self.num_layers - 1)
            ]
        )
        self.decode_time = nn.ModuleList(
            [
                TimestepMLP(time_embed_dim, self.hidden_dim[i])
                for i in range(self.num_layers - 1, 0, -1)
            ]
        )
        self.decode_cond = nn.ModuleList(
            [nn.Linear(cond_dim, self.hidden_dim[i]) for i in range(self.num_layers - 1, 0, -1)]
        )
        self.decode_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_dim[i], self.hidden_dim[i - 1]),
                    nn.LayerNorm(self.hidden_dim[i - 1]),
                    act(),
                    nn.Dropout(dropout),
                )
                for i in range(self.num_layers - 1, 0, -1)
            ]
        )
        self.output_layer = nn.Linear(self.hidden_dim[0], embed_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: Optional[torch.Tensor] = None):
        x = self.input_layer(x)
        skips = []
        for i in range(self.num_layers - 1):
            skips.append(x)
            te = self.encode_time[i](t)
            ce = self.encode_cond[i](c) if c is not None else 0
            x = x + te + ce
            x = self.encode_layers[i](x)
        for i in range(self.num_layers - 1):
            te = self.decode_time[i](t)
            ce = self.decode_cond[i](c) if c is not None else 0
            x = x + te + ce
            x = self.decode_layers[i](x)
            x = x + skips[-1 - i]
        return self.output_layer(x)


def _token_center_ms(
    windows_ms: Sequence[Tuple[float, float]],
    pool_len: int,
) -> torch.Tensor:
    """Return (n*k,) center times in ms for tokens (win, local_t)."""
    centers = []
    for s_ms, e_ms in windows_ms:
        for j in range(pool_len):
            centers.append(s_ms + (j + 0.5) / pool_len * (e_ms - s_ms))
    return torch.tensor(centers, dtype=torch.float32)


class TemporalAttentionScheduler(nn.Module):
    """
    F_E (B,6,25,10) -> tokens (B,60,25) -> H (B,60,128)
    Q from diffusion step t; attend over 60 tokens -> Z_T (B,1024)
    """

    def __init__(
        self,
        n_spatial: int = 25,
        pool_len: int = 10,
        token_dim: int = 128,
        out_dim: int = 1024,
        time_embed_dim: int = 128,
        windows_ms=None,
        temporal_len: int = 250,
    ):
        super().__init__()
        if windows_ms is None:
            windows_ms = EEG_TEMPORAL_WINDOWS['win6_unequal_overlap']
        self.n_spatial = n_spatial
        self.pool_len = pool_len
        self.token_dim = token_dim
        self.n_win = len(windows_ms)
        self.n_tokens = self.n_win * pool_len

        self.token_proj = nn.Linear(n_spatial, token_dim)
        centers = _token_center_ms(windows_ms, pool_len)  # ms
        # also keep sample-index scale for PE
        centers_idx = centers * temporal_len / 1000.0
        self.register_buffer('token_time', centers_idx)  # (60,)

        self.pos_mlp = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.SiLU(),
            nn.Linear(token_dim, token_dim),
        )
        self.t_embed = TimestepMLP(time_embed_dim, token_dim)
        self.W_q = nn.Linear(token_dim, token_dim)
        self.W_k = nn.Linear(token_dim, token_dim)
        self.W_v = nn.Linear(token_dim, token_dim)
        self.W_o = nn.Linear(token_dim, out_dim)

    def forward(
        self, t: torch.Tensor, f_e: torch.Tensor, return_attn: bool = False
    ):
        # f_e: B, n, m, k  with m=25, k=10, n=6
        B, n, m, k = f_e.shape
        assert n == self.n_win and m == self.n_spatial and k == self.pool_len
        tokens = f_e.permute(0, 1, 3, 2).reshape(B, self.n_tokens, m)  # B,60,25
        h = self.token_proj(tokens)  # B,60,128
        pe = self.pos_mlp(sinusoidal_time_embed(self.token_time, self.token_dim))  # 60,128
        h = h + pe.unsqueeze(0)

        q = self.W_q(self.t_embed(t)).unsqueeze(1)  # B,1,128
        keys = self.W_k(h)
        vals = self.W_v(h)
        scale = self.token_dim ** -0.5
        attn = torch.softmax((q @ keys.transpose(-1, -2)) * scale, dim=-1)  # B,1,60
        r = attn @ vals  # B,1,128
        z_t = self.W_o(r.squeeze(1))  # B,1024
        if return_attn:
            return z_t, attn.squeeze(1)  # B,1024 ; B,60
        return z_t


class PriorWithEEGCondition(nn.Module):
    """
    mode='r1': C = Z_E
    mode='r2': C = Z_E + gamma * TemporalAttention(t, F_E), gamma init 0
    """

    def __init__(self, mode: str = 'r1', embed_dim: int = 1024, dropout: float = 0.0):
        super().__init__()
        if mode not in ('r1', 'r2'):
            raise ValueError(mode)
        self.mode = mode
        self.prior = DiffusionPriorUNet(embed_dim=embed_dim, cond_dim=embed_dim, dropout=dropout)
        self.temporal = None
        self.gamma = None
        if mode == 'r2':
            self.temporal = TemporalAttentionScheduler(out_dim=embed_dim)
            self.gamma = nn.Parameter(torch.zeros(1))

    @property
    def embed_dim(self):
        return self.prior.embed_dim

    def build_condition(self, t: torch.Tensor, z_e: torch.Tensor, f_e: Optional[torch.Tensor]):
        if self.mode == 'r1' or self.temporal is None or f_e is None:
            return z_e
        z_t = self.temporal(t, f_e)
        return z_e + self.gamma * z_t

    def forward(self, x, t, z_e, f_e=None, drop_cond: bool = False):
        if drop_cond:
            c = None
        else:
            c = self.build_condition(t, z_e, f_e)
        return self.prior(x, t, c)
