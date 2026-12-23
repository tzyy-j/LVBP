"""CPU smoke tests for R8–R11 temporal recon modules + losses."""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_temporal import (  # noqa: E402
    GlobalLocalTemporalConv,
    GlobalLocalTemporalTransformer,
    GlobalTemporalTransformer,
    MLPFromZE,
    build_recon_model,
    count_params,
)
from recon_train_temporal import compute_loss  # noqa: E402


def test_shapes():
    f = torch.randn(4, 6, 25, 10)
    z = F.normalize(torch.randn(4, 1024), dim=-1)
    for name, m in [
        ("r8", MLPFromZE()),
        ("r9", GlobalTemporalTransformer()),
        ("r10", GlobalLocalTemporalTransformer(fuse_mode="fuse")),
        ("r11", GlobalLocalTemporalConv()),
    ]:
        if name == "r8":
            pred, aux = m(z, f)
        else:
            pred, aux = m(f)
        assert pred.shape == (4, 1024), (name, pred.shape)
        if name != "r8":
            assert aux["z_e"].shape == (4, 512)
            assert aux["f_prime"].shape == (4, 6, 512)
        print("OK shape", name, "params", count_params(m))


def test_r10_residual_and_modes():
    f = torch.randn(2, 6, 25, 10)
    for mode in ("global", "local", "fuse"):
        m = GlobalLocalTemporalTransformer(fuse_mode=mode)
        pred, aux = m(f)
        assert pred.shape[-1] == 1024
        # residual: f_prime != transformer window alone when tokens0 nonzero
        assert aux["f_prime"].abs().sum() > 0
    # gamma=0 fuse == global path into same head weights only if same z_e path
    m = GlobalLocalTemporalTransformer(fuse_mode="fuse")
    with torch.no_grad():
        m.fuse.gamma.zero_()
        z_e, f_p = m.encode(f)
        a = m.fuse.head(z_e)
        b = m.fuse(z_e, f_p)
        assert torch.allclose(a, b, atol=1e-5)
    print("OK r10 modes + gamma0")


def test_losses():
    pred = torch.randn(8, 1024)
    raw = torch.randn(8, 1024)
    norms = raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    zn = raw / norms
    for name in ("cosine", "mse", "mse_infonce"):
        loss, parts = compute_loss(pred, raw, zn, name, 0.5, 0.07)
        assert loss.ndim == 0 and torch.isfinite(loss)
        print("OK loss", name, float(loss), parts)


def test_build_and_r10d_local_aux():
    f = torch.randn(4, 6, 25, 10)
    m = build_recon_model("r10_d", l2_out=False)
    pred, aux = m(f)
    z_l = m.fuse.agg(aux["f_prime"])
    pred_l = m.fuse.head(z_l)
    assert pred_l.shape == pred.shape
    print("OK r10_d dual heads")


def test_dual_embed_helper():
    from recon_sdxl_generator import _as_ip_adapter_embeds

    g = torch.randn(2, 1024)
    e = _as_ip_adapter_embeds(g, "cpu", torch.float32)
    assert e.shape == (2, 1, 1024)
    stacked = torch.cat([e, e], dim=1)
    assert stacked.shape == (2, 2, 1024)
    print("OK dual embed shapes")


def main():
    test_shapes()
    test_r10_residual_and_modes()
    test_losses()
    test_build_and_r10d_local_aux()
    test_dual_embed_helper()
    print("ALL R8-R11 SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
