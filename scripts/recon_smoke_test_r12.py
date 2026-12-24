"""Smoke tests for R12 shapes, γ=0 identity, dynamic vs static-query, packing."""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.recon_dynamic_cond import (  # noqa: E402
    DEFAULT_TURBO_TIMESTEPS,
    DynamicCond,
    build_r12_model,
    pack_ip_adapter_embeds,
)


def main():
    B = 4
    z_e = torch.randn(B, 1024)
    f_e = torch.randn(B, 6, 25, 10)
    print("=== R12 smoke ===")

    # shapes per mode (eval: disable Transformer dropout)
    for mode in ("r12_1", "r12_2", "r12_3", "r12_4a", "r12_4b"):
        m = build_r12_model(mode, freeze_global=False, freeze_local_encoder=False)
        m.eval()
        t = torch.tensor([DEFAULT_TURBO_TIMESTEPS[0]] * B)
        with torch.no_grad():
            if mode == "r12_1":
                h, aux = m(z_e, f_e)
            elif mode in ("r12_2", "r12_4b"):
                h, aux = m(z_e, f_e, t=None)
            else:
                h, aux = m(z_e, f_e, t=t)
        assert h.shape == (B, 1024), (mode, h.shape)
        assert aux["h_g"].shape == (B, 1024)
        emb = pack_ip_adapter_embeds(h)
        assert emb.shape == (B, 1, 1024), emb.shape
        print("OK", mode, "h", tuple(h.shape), "pack", tuple(emb.shape))

    # γ=0 → h_t == h_g
    m = build_r12_model("r12_4a", freeze_global=False, freeze_local_encoder=False)
    m.eval()
    t = torch.tensor([999] * B)
    with torch.no_grad():
        h, aux = m(z_e, f_e, t=t)
    assert torch.allclose(h, aux["h_g"], atol=1e-5), "r12_4a should equal h_g"
    print("OK r12_4a gamma0 identity")

    # dynamic: different t → different attn / h_t (random init should differ)
    m = build_r12_model("r12_3", freeze_global=False, freeze_local_encoder=False)
    m.eval()
    hs, attns = [], []
    with torch.no_grad():
        for tv in DEFAULT_TURBO_TIMESTEPS:
            t = torch.full((B,), tv)
            h, aux = m(z_e, f_e, t=t)
            hs.append(h)
            attns.append(aux["attn"])
    diff_h = (hs[0] - hs[-1]).abs().mean().item()
    diff_a = (attns[0] - attns[-1]).abs().mean().item()
    print("dynamic Δh={:.6f} Δattn={:.6f}".format(diff_h, diff_a))
    assert diff_h > 1e-6 or diff_a > 1e-6, "dynamic should vary with t (random init)"

    # 4b: static query — same h across t
    m = build_r12_model("r12_4b", freeze_global=False, freeze_local_encoder=False)
    m.eval()
    with torch.no_grad():
        h0, _ = m(z_e, f_e, t=torch.full((B,), 999))
        h1, _ = m(z_e, f_e, t=torch.full((B,), 249))
    assert torch.allclose(h0, h1, atol=1e-5), "r12_4b must be t-invariant"
    print("OK r12_4b t-invariant")

    # DynamicCond unit
    cond = DynamicCond(mode="dynamic", gamma_init=0.01)
    f_prime = torch.randn(B, 6, 512)
    h_l, gamma, attn = cond(f_prime, t=torch.full((B,), 500))
    assert h_l.shape == (B, 1024) and gamma.shape[0] == B and attn.shape == (B, 6)
    assert torch.allclose(attn.sum(-1), torch.ones(B), atol=1e-4)
    print("OK DynamicCond attn sum=1 gamma~", float(gamma.mean()))

    # mock per-step update list (pipeline contract)
    steps = []
    for i, tv in enumerate(DEFAULT_TURBO_TIMESTEPS):
        steps.append({"step": i, "t": tv})
    assert len(steps) == 4 and steps[0]["t"] != steps[-1]["t"]
    print("OK turbo timesteps", DEFAULT_TURBO_TIMESTEPS)

    print("ALL R12 SMOKE PASSED")


if __name__ == "__main__":
    main()
