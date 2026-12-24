"""Smoke tests for R12 shapes, γ init, mock per-step IP inject, Turbo timesteps."""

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
    softplus_inv,
)


def _mock_denoise_loop(embeds_fn, timesteps, unet_calls):
    """Minimal stand-in for generate_ip_adapter_embeds denoise body."""
    image_embeds = None
    for i, t in enumerate(timesteps):
        step_emb = embeds_fn(i, t)
        assert torch.is_tensor(step_emb)
        image_embeds = step_emb
        # contract: UNet sees the *updated* embeds for this step
        unet_calls.append(
            {
                "step": i,
                "t": int(t) if not torch.is_tensor(t) else int(t.item()),
                "emb_id": id(image_embeds),
                "emb_norm": float(image_embeds.float().reshape(-1).norm().cpu()),
                "emb_mean": float(image_embeds.float().mean().cpu()),
            }
        )
    return image_embeds


def check_turbo_scheduler_timesteps(num_steps=4):
    """Compare training DEFAULT_TURBO_TIMESTEPS vs real SDXL-Turbo scheduler if available."""
    path = os.environ.get("SDXL_TURBO_PATH", "").strip()
    report = {
        "train_timesteps": list(DEFAULT_TURBO_TIMESTEPS),
        "sched_timesteps": None,
        "match": None,
        "source": None,
        "note": None,
    }
    try:
        from diffusers import EulerDiscreteScheduler
        from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
            retrieve_timesteps,
        )
    except Exception as e:
        report["note"] = "diffusers unavailable: {}".format(e)
        return report

    sched = None
    if path and os.path.isdir(path):
        try:
            sched = EulerDiscreteScheduler.from_pretrained(path, subfolder="scheduler")
            report["source"] = path
        except Exception as e:
            report["note"] = "load from SDXL_TURBO_PATH failed: {}".format(e)
    if sched is None:
        # public turbo config fallback (no weights needed if hub online; else skip)
        try:
            sched = EulerDiscreteScheduler.from_pretrained(
                "stabilityai/sdxl-turbo", subfolder="scheduler"
            )
            report["source"] = "stabilityai/sdxl-turbo (hub)"
        except Exception as e:
            report["note"] = (report.get("note") or "") + " hub fallback failed: {}".format(e)
            return report

    device = torch.device("cpu")
    timesteps, n = retrieve_timesteps(sched, num_steps, device, None)
    ts = [int(x) for x in timesteps.tolist()]
    report["sched_timesteps"] = ts
    report["match"] = ts == list(DEFAULT_TURBO_TIMESTEPS)
    if not report["match"]:
        report["note"] = (
            "MISMATCH: train uses {} but scheduler returned {}. "
            "Update DEFAULT_TURBO_TIMESTEPS or sample from real sched in training.".format(
                list(DEFAULT_TURBO_TIMESTEPS), ts
            )
        )
    return report


def main():
    B = 4
    z_e = torch.randn(B, 1024)
    f_e = torch.randn(B, 6, 25, 10)
    print("=== R12 smoke ===")

    # --- γ init: softplus(gamma_scale) == gamma_init ---
    g0 = 0.01
    inv = softplus_inv(g0)
    soft = float(F.softplus(torch.tensor([inv])))
    print(
        "gamma_init={} softplus_inv={:.6f} softplus(inv)={:.6f}".format(g0, inv, soft)
    )
    assert abs(soft - g0) < 1e-5, "softplus_inv broken"

    cond = DynamicCond(mode="dynamic", gamma_init=0.01)
    scale_sp = float(F.softplus(cond.gamma_scale).detach())
    print("DynamicCond softplus(gamma_scale)={:.6f} (want ≈0.01)".format(scale_sp))
    assert abs(scale_sp - 0.01) < 1e-4, "gamma_scale init wrong: {}".format(scale_sp)
    # effective γ ≈ sigmoid(MLP≈0) * scale ≈ 0.5 * 0.01 at random init of last layer
    f_prime = torch.randn(B, 6, 512)
    with torch.no_grad():
        _hl, gamma, attn = cond(f_prime, t=torch.full((B,), 500))
    print(
        "OK gamma init: softplus(scale)={:.4f} mean_gamma≈{:.4f} "
        "(sigmoid gate * scale; static_gamma={:.4f})".format(
            scale_sp, float(gamma.mean()), float(cond.static_gamma)
        )
    )
    assert torch.allclose(attn.sum(-1), torch.ones(B), atol=1e-4)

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

    # fuse_cached must not need f_e re-encode
    m = build_r12_model("r12_3", freeze_global=False, freeze_local_encoder=False)
    m.eval()
    with torch.no_grad():
        h_g = m.global_embed(z_e)
        fp = m.encode_local(f_e)
        h_a, _ = m.fuse_cached(h_g, fp, t=torch.full((B,), 999))
        h_b, _ = m(z_e, f_e, t=torch.full((B,), 999))
    assert torch.allclose(h_a, h_b, atol=1e-5), "fuse_cached != forward"
    print("OK fuse_cached matches forward")

    # dynamic: different t → different attn / h_t
    hs, attns = [], []
    with torch.no_grad():
        for tv in DEFAULT_TURBO_TIMESTEPS:
            h, aux = m(z_e, f_e, t=torch.full((B,), tv))
            hs.append(h)
            attns.append(aux["attn"])
    diff_h = (hs[0] - hs[-1]).abs().mean().item()
    diff_a = (attns[0] - attns[-1]).abs().mean().item()
    print("dynamic Δh={:.6f} Δattn={:.6f}".format(diff_h, diff_a))
    assert diff_h > 1e-6 or diff_a > 1e-6, "dynamic should vary with t"

    # 4b: static query — same h across t
    m4b = build_r12_model("r12_4b", freeze_global=False, freeze_local_encoder=False)
    m4b.eval()
    with torch.no_grad():
        h0, _ = m4b(z_e, f_e, t=torch.full((B,), 999))
        h1, _ = m4b(z_e, f_e, t=torch.full((B,), 249))
    assert torch.allclose(h0, h1, atol=1e-5), "r12_4b must be t-invariant"
    print("OK r12_4b t-invariant")

    # --- Mock pipeline: 4 UNet calls, embeds updated each step before UNet ---
    m = build_r12_model("r12_3", freeze_global=False, freeze_local_encoder=False)
    m.eval()
    with torch.no_grad():
        h_g = m.global_embed(z_e[:1])
        fp = m.encode_local(f_e[:1])
    emb_norms = []

    def embeds_fn(i, t):
        t_b = torch.tensor([int(t)], dtype=torch.long)
        with torch.no_grad():
            h_t, _ = m.fuse_cached(h_g, fp, t=t_b)
        emb = pack_ip_adapter_embeds(h_t).squeeze(1)
        emb_norms.append(float(emb.float().norm()))
        return emb

    unet_calls = []
    _mock_denoise_loop(embeds_fn, list(DEFAULT_TURBO_TIMESTEPS), unet_calls)
    assert len(unet_calls) == 4, unet_calls
    assert [c["step"] for c in unet_calls] == [0, 1, 2, 3]
    assert [c["t"] for c in unet_calls] == list(DEFAULT_TURBO_TIMESTEPS)
    means = [c["emb_mean"] for c in unet_calls]
    assert max(means) - min(means) > 1e-8 or max(emb_norms) - min(emb_norms) > 1e-6
    print(
        "OK mock pipeline: {} UNet calls, t={}, emb_meanΔ={:.6g}".format(
            len(unet_calls),
            [c["t"] for c in unet_calls],
            max(means) - min(means),
        )
    )

    # --- Scheduler vs training timesteps ---
    sched_rep = check_turbo_scheduler_timesteps(4)
    print(
        "scheduler check: source={} train={} sched={} match={}".format(
            sched_rep.get("source"),
            sched_rep.get("train_timesteps"),
            sched_rep.get("sched_timesteps"),
            sched_rep.get("match"),
        )
    )
    if sched_rep.get("note"):
        print("NOTE:", sched_rep["note"])
    if sched_rep.get("match") is False:
        # hard fail only when we successfully loaded a scheduler and it disagrees
        raise AssertionError(sched_rep["note"])
    if sched_rep.get("match") is True:
        print("OK train timesteps == SDXL-Turbo scheduler timesteps")
    else:
        print(
            "WARN: could not load Turbo scheduler offline; "
            "set SDXL_TURBO_PATH to verify. train uses",
            DEFAULT_TURBO_TIMESTEPS,
        )

    print("ALL R12 SMOKE PASSED")
    print(
        "SUMMARY gamma: softplus(gamma_scale)={:.6f} "
        "softplus_inv(0.01)={:.6f}".format(scale_sp, inv)
    )


if __name__ == "__main__":
    main()
