"""EEG→CLIP direct mappers for Exp-R4.5 / R5 / R6 (no diffusion prior).

Modes
-----
mlp         : R4.5 baseline — MLP(Z_E)
mlp_st      : R5 — Z_E + γ · SpatioTemporalEncode(F_E) → MLP
mlp_static  : R6 — Z_E + γ · StaticWindowFusion(F_E) → MLP  (no diffusion step t)

R5 encodes 60 tokens with PE, then **flattens** (not mean-pools) so position
encodings remain distinguishable before the Linear→1024 map.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.Encoder import EEG_TEMPORAL_WINDOWS
from models.recon_prior import sinusoidal_time_embed, _token_center_ms

MLP_MODES = ("mlp", "mlp_st", "mlp_static")


def normalize_mlp_mode(mode: str) -> str:
    m = mode.lower().strip()
    if m not in MLP_MODES:
        raise ValueError("unknown mlp mode {!r}; expected {}".format(mode, MLP_MODES))
    return m


class MLPMapper(nn.Module):
    """R4.5: Linear(1024→2048)→GELU→Linear(2048→1024)→L2."""

    def __init__(self, dim: int = 1024, hidden: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, z_e: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(z_e), dim=-1)


class SpatioTemporalEncoder(nn.Module):
    """F_E (B,6,25,10) → 60 tokens → Linear+PE → flatten → Linear(7680→1024).

    Flatten preserves token order / PE; mean-pool would collapse PE to a constant.
    """

    def __init__(
        self,
        n_spatial: int = 25,
        pool_len: int = 10,
        token_dim: int = 128,
        out_dim: int = 1024,
        windows_ms=None,
        temporal_len: int = 250,
        use_pe: bool = True,
    ):
        super().__init__()
        if windows_ms is None:
            windows_ms = EEG_TEMPORAL_WINDOWS["win6_unequal_overlap"]
        self.n_win = len(windows_ms)
        self.n_spatial = n_spatial
        self.pool_len = pool_len
        self.n_tokens = self.n_win * pool_len
        self.token_dim = token_dim
        self.use_pe = use_pe

        self.token_proj = nn.Linear(n_spatial, token_dim)
        self.out = nn.Linear(self.n_tokens * token_dim, out_dim)
        if use_pe:
            centers = _token_center_ms(windows_ms, pool_len)
            centers_idx = centers * temporal_len / 1000.0
            self.register_buffer("token_time", centers_idx)
            self.pos_mlp = nn.Sequential(
                nn.Linear(token_dim, token_dim),
                nn.SiLU(),
                nn.Linear(token_dim, token_dim),
            )

    def forward(self, f_e: torch.Tensor) -> torch.Tensor:
        B, n, m, k = f_e.shape
        assert n == self.n_win and m == self.n_spatial and k == self.pool_len
        tokens = f_e.permute(0, 1, 3, 2).reshape(B, self.n_tokens, m)
        h = self.token_proj(tokens)
        if self.use_pe:
            pe = self.pos_mlp(sinusoidal_time_embed(self.token_time, self.token_dim))
            h = h + pe.unsqueeze(0)
        return self.out(h.reshape(B, -1))


class StaticWindowFusion(nn.Module):
    """Learnable softmax weights over 6 time windows (no diffusion step t).

    Per window: mean over pool_len → (B,6,25) → Linear → (B,6,128)
    Z_T = W_o(sum_w α_w H_w)
    """

    def __init__(
        self,
        n_spatial: int = 25,
        pool_len: int = 10,
        token_dim: int = 128,
        out_dim: int = 1024,
        n_win: int = 6,
    ):
        super().__init__()
        self.n_spatial = n_spatial
        self.pool_len = pool_len
        self.n_win = n_win
        self.token_proj = nn.Linear(n_spatial, token_dim)
        self.win_logits = nn.Parameter(torch.zeros(n_win))
        self.out = nn.Linear(token_dim, out_dim)

    def forward(self, f_e: torch.Tensor, return_weights: bool = False):
        B, n, m, k = f_e.shape
        assert n == self.n_win and m == self.n_spatial and k == self.pool_len
        win = f_e.mean(dim=-1)
        h = self.token_proj(win)  # B,6,D
        w = torch.softmax(self.win_logits, dim=0)  # (6,)
        pooled = (h * w.view(1, self.n_win, 1)).sum(dim=1)
        z_t = self.out(pooled)
        if return_weights:
            return z_t, w
        return z_t


class SpatioTemporalMLP(nn.Module):
    """R5: ĥ = MLP(Z_E + γ · STEncode(F_E)). γ init 0 → starts as R4.5 if MLP loaded."""

    def __init__(self, dim: int = 1024, hidden: int = 2048):
        super().__init__()
        self.encoder = SpatioTemporalEncoder(out_dim=dim)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.mlp = MLPMapper(dim=dim, hidden=hidden)

    def forward(self, z_e: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
        z_t = self.encoder(f_e)
        return self.mlp(z_e + self.gamma * z_t)


class StaticTemporalMLP(nn.Module):
    """R6: ĥ = MLP(Z_E + γ · StaticWindowFusion(F_E))."""

    def __init__(self, dim: int = 1024, hidden: int = 2048):
        super().__init__()
        self.fusion = StaticWindowFusion(out_dim=dim)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.mlp = MLPMapper(dim=dim, hidden=hidden)

    def forward(self, z_e: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
        z_t = self.fusion(f_e)
        return self.mlp(z_e + self.gamma * z_t)


def build_mlp_mapper(mode: str = "mlp", dim: int = 1024, hidden: int = 2048) -> nn.Module:
    mode = normalize_mlp_mode(mode)
    if mode == "mlp":
        return MLPMapper(dim=dim, hidden=hidden)
    if mode == "mlp_st":
        return SpatioTemporalMLP(dim=dim, hidden=hidden)
    return StaticTemporalMLP(dim=dim, hidden=hidden)


def mlp_forward(
    model: nn.Module,
    z_e: torch.Tensor,
    f_e: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified forward for mlp / mlp_st / mlp_static."""
    if isinstance(model, (SpatioTemporalMLP, StaticTemporalMLP)):
        if f_e is None:
            raise ValueError("{} requires f_e".format(type(model).__name__))
        return model(z_e, f_e)
    return model(z_e)


def extract_mlp_head_state_dict(blob_or_sd) -> dict:
    """Pull MLPMapper.net.* weights from an R4.5 / R5 / R6 checkpoint blob or state_dict."""
    sd = blob_or_sd["model"] if isinstance(blob_or_sd, dict) and "model" in blob_or_sd else blob_or_sd
    out = {}
    for k, v in sd.items():
        if k.startswith("mlp.net."):
            out[k[len("mlp.") :]] = v  # → net.*
        elif k.startswith("net."):
            out[k] = v
    if not out:
        raise KeyError("no MLP head weights (net.* / mlp.net.*) in checkpoint")
    return out


def load_mlp_head_from_ckpt(model: nn.Module, ckpt_path: str) -> None:
    """Copy R4.5 MLP head into model (or model.mlp). Leaves γ / temporal modules untouched."""
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    head_sd = extract_mlp_head_state_dict(blob)
    target = model.mlp if hasattr(model, "mlp") and not isinstance(model, MLPMapper) else model
    target.load_state_dict(head_sd, strict=True)
