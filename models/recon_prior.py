"""Diffusion prior + EEG temporal conditioning for reconstruction.

Modes
-----
r1         : C = Z_E
r2         : C_t = Z_E + gamma * TemporalAttention(t, F_E)     # dynamic (legacy name)
r2_dynamic : alias of r2
r2_static  : C   = Z_E + gamma * TemporalAttention(t=500, F_E)  # Query fixed
r2_mean    : C   = Z_E + gamma * W_o(Mean(H))                   # no attention (R5.2)
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.Encoder import EEG_TEMPORAL_WINDOWS, _ms_to_idx

PRIOR_MODES = ("r1", "r2", "r2_dynamic", "r2_static", "r2_mean")
STATIC_QUERY_T = 500


def normalize_mode(mode: str) -> str:
    m = mode.lower().strip()
    if m == "r2_dynamic":
        return "r2"
    if m not in ("r1", "r2", "r2_static", "r2_mean"):
        raise ValueError("unknown prior mode {!r}; expected {}".format(mode, PRIOR_MODES))
    return m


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
        # R5.7: set once before a sampling trajectory; reused across all diffusion steps
        self._content_shuffle_perm = None

    def set_content_shuffle_perm(self, perm: Optional[torch.Tensor] = None, seed: Optional[int] = None):
        """Fix token-content permutation for one full prior sampling run (R5.7)."""
        if perm is not None:
            self._content_shuffle_perm = perm.long().view(-1)
            return
        if seed is None:
            seed = 0
        g = torch.Generator()
        g.manual_seed(int(seed))
        self._content_shuffle_perm = torch.randperm(self.n_tokens, generator=g)

    def clear_content_shuffle_perm(self):
        self._content_shuffle_perm = None

    def encode_tokens(self, f_e: torch.Tensor) -> torch.Tensor:
        # f_e: B, n, m, k  -> H: B,60,128
        B, n, m, k = f_e.shape
        assert n == self.n_win and m == self.n_spatial and k == self.pool_len
        tokens = f_e.permute(0, 1, 3, 2).reshape(B, self.n_tokens, m)
        h = self.token_proj(tokens)
        pe = self.pos_mlp(sinusoidal_time_embed(self.token_time, self.token_dim))
        return h + pe.unsqueeze(0)

    def forward(
        self,
        t: torch.Tensor,
        f_e: torch.Tensor,
        return_attn: bool = False,
        shuffle_token_content: bool = False,
    ):
        """
        shuffle_token_content: permute content tokens while keeping positional PE
        fixed (breaks content↔time correspondence; for R5.7-style ablation).
        """
        h = self.encode_tokens(f_e)  # B,60,128
        if shuffle_token_content:
            # Must reuse one perm for the whole denoising trajectory (set_content_shuffle_perm).
            perm = self._content_shuffle_perm
            if perm is None:
                raise RuntimeError(
                    "shuffle_token_content=True but no fixed perm; "
                    "call temporal.set_content_shuffle_perm(seed=...) once before sampling"
                )
            perm = perm.to(device=h.device)
            B, n, m, k = f_e.shape
            tokens = f_e.permute(0, 1, 3, 2).reshape(B, self.n_tokens, m)
            tokens = tokens[:, perm, :]
            h = self.token_proj(tokens)
            pe = self.pos_mlp(sinusoidal_time_embed(self.token_time, self.token_dim))
            h = h + pe.unsqueeze(0)

        q = self.W_q(self.t_embed(t)).unsqueeze(1)  # B,1,128
        keys = self.W_k(h)
        vals = self.W_v(h)
        scale = self.token_dim ** -0.5
        attn = torch.softmax((q @ keys.transpose(-1, -2)) * scale, dim=-1)  # B,1,60
        r = attn @ vals  # B,1,128
        z_t = self.W_o(r.squeeze(1))  # B,1024
        if return_attn:
            return z_t, attn.squeeze(1)
        return z_t

    def forward_mean_pool(self, f_e: torch.Tensor) -> torch.Tensor:
        """R5.2: Z_T = W_o(Mean(H)) — no attention / no diffusion-step query."""
        h = self.encode_tokens(f_e)  # B,60,128
        return self.W_o(h.mean(dim=1))


class PriorWithEEGCondition(nn.Module):
    """
    mode='r1'        : C = Z_E
    mode='r2'        : C = Z_E + gamma * TemporalAttention(t, F_E)
    mode='r2_static' : C = Z_E + gamma * TemporalAttention(t=500, F_E)
    mode='r2_mean'   : C = Z_E + gamma * W_o(Mean(H))
    """

    def __init__(
        self,
        mode: str = 'r1',
        embed_dim: int = 1024,
        dropout: float = 0.0,
        static_query_t: int = STATIC_QUERY_T,
    ):
        super().__init__()
        self.mode = normalize_mode(mode)
        self.static_query_t = int(static_query_t)
        self.prior = DiffusionPriorUNet(embed_dim=embed_dim, cond_dim=embed_dim, dropout=dropout)
        self.temporal = None
        self.gamma = None
        if self.mode in ('r2', 'r2_static', 'r2_mean'):
            self.temporal = TemporalAttentionScheduler(out_dim=embed_dim)
            self.gamma = nn.Parameter(torch.zeros(1))

    @property
    def embed_dim(self):
        return self.prior.embed_dim

    def temporal_query_t(self, t: torch.Tensor, force_static: bool = False) -> torch.Tensor:
        if force_static or self.mode == 'r2_static':
            return torch.full_like(t, self.static_query_t)
        return t

    def build_condition(
        self,
        t: torch.Tensor,
        z_e: torch.Tensor,
        f_e: Optional[torch.Tensor],
        force_static_query: bool = False,
        force_gamma_zero: bool = False,
        shuffle_token_content: bool = False,
    ):
        if self.mode == 'r1' or self.temporal is None or f_e is None:
            return z_e
        if self.mode == 'r2_mean':
            z_t = self.temporal.forward_mean_pool(f_e)
        else:
            t_q = self.temporal_query_t(t, force_static=force_static_query)
            z_t = self.temporal(
                t_q, f_e, shuffle_token_content=shuffle_token_content
            )
        if force_gamma_zero:
            return z_e
        return z_e + self.gamma * z_t

    def forward(
        self,
        x,
        t,
        z_e,
        f_e=None,
        drop_cond: bool = False,
        force_static_query: bool = False,
        force_gamma_zero: bool = False,
        shuffle_token_content: bool = False,
    ):
        if drop_cond:
            c = None
        else:
            c = self.build_condition(
                t,
                z_e,
                f_e,
                force_static_query=force_static_query,
                force_gamma_zero=force_gamma_zero,
                shuffle_token_content=shuffle_token_content,
            )
        # U-Net always sees the true diffusion timestep t
        return self.prior(x, t, c)
