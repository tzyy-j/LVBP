"""CPU/GPU synthetic smoke for R14-1A/B/C + R14-A-G (no data files, no SDXL).

Real forward + mse_infonce loss + backward. Does not touch running R13 jobs.
"""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_r14 import (  # noqa: E402
    R14AG_Model,
    build_r14_1,
    local_token_diagnostics,
)
from recon_train_temporal import compute_loss  # noqa: E402


def smoke_r14_1(mode: str, device: torch.device, B: int = 8):
    model = build_r14_1(mode, fuse_mode="global", l2_out=False).to(device)
    f_e = torch.randn(B, 6, 25, 10, device=device)
    z_raw = torch.randn(B, 1024, device=device)
    z_norm = F.normalize(z_raw, dim=-1)
    model.train()
    pred, aux = model(f_e)
    assert pred.shape == (B, 1024), pred.shape
    assert aux["f_prime"].shape == (B, 6, 512), aux["f_prime"].shape
    assert aux["tokens0"].shape == (B, 6, 512)
    if mode == "r14_1b":
        # bypass: F' identical to tokens0
        assert torch.allclose(aux["f_prime"], aux["tokens0"])
    loss, parts = compute_loss(pred, z_raw, z_norm, "mse_infonce", 0.5, 0.07)
    loss.backward()
    diag = local_token_diagnostics(aux["tokens0"].detach(), aux["f_prime"].detach())
    n_params = sum(p.numel() for p in model.parameters())
    print(
        "OK",
        mode,
        "pred",
        tuple(pred.shape),
        "params",
        n_params,
        "loss",
        float(loss),
        "diag",
        diag,
        "parts",
        parts,
    )
    if mode == "r14_1c":
        print("  alpha=", aux.get("alpha"))


def smoke_r14_a(device: torch.device, B: int = 4):
    model = R14AG_Model(n_temporal=6, l2_out=False).to(device)
    x = torch.randn(B, 63, 250, device=device)
    z_raw = torch.randn(B, 1024, device=device)
    z_norm = F.normalize(z_raw, dim=-1)
    model.train()
    pred, aux = model(x)
    assert pred.shape == (B, 1024), pred.shape
    assert aux["f_t"].shape == (B, 6, 16), aux["f_t"].shape
    assert aux["z_e"].shape == (B, 1024)
    loss, parts = compute_loss(pred, z_raw, z_norm, "mse_infonce", 0.5, 0.07)
    loss.backward()
    n_params = sum(p.numel() for p in model.parameters())
    print(
        "OK r14_a_g",
        "pred",
        tuple(pred.shape),
        "f_t",
        tuple(aux["f_t"].shape),
        "params",
        n_params,
        "loss",
        float(loss),
        "parts",
        parts,
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device=", device)
    t0 = time.time()
    for m in ("r14_1a", "r14_1b", "r14_1c"):
        smoke_r14_1(m, device)
    smoke_r14_a(device)
    print("ALL_SMOKE_OK elapsed={:.2f}s".format(time.time() - t0))


if __name__ == "__main__":
    main()
