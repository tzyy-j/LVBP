"""Smoke tests for R12: γ init, fuse_cached, real pipeline loop, Turbo timesteps."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager

import torch
import torch.nn as nn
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
    """Standalone contract check (kept); real pipeline test is separate."""
    image_embeds = None
    for i, t in enumerate(timesteps):
        step_emb = embeds_fn(i, t)
        assert torch.is_tensor(step_emb)
        image_embeds = step_emb
        unet_calls.append(
            {
                "step": i,
                "t": int(t) if not torch.is_tensor(t) else int(t.item()),
                "emb_mean": float(image_embeds.float().mean().cpu()),
                "emb_norm": float(image_embeds.float().reshape(-1).norm().cpu()),
            }
        )
    return image_embeds


def check_turbo_scheduler_timesteps(num_steps=4):
    """Use the SAME loader as generation: DiffusionPipeline.from_pretrained(sdxl_path)."""
    path = os.environ.get("SDXL_TURBO_PATH", "").strip()
    report = {
        "train_timesteps": list(DEFAULT_TURBO_TIMESTEPS),
        "sched_timesteps": None,
        "scheduler_class": None,
        "match": None,
        "source": None,
        "note": None,
    }
    try:
        from diffusers import DiffusionPipeline
    except Exception as e:
        report["note"] = "diffusers unavailable: {}".format(e)
        return report

    if not path or not os.path.isdir(path):
        report["note"] = (
            "set SDXL_TURBO_PATH to local turbo dir "
            "(same as recon_sdxl_generator) to verify scheduler"
        )
        return report

    try:
        # Match Generator4Embeds: load pipeline from the same directory
        pipe = DiffusionPipeline.from_pretrained(
            path, torch_dtype=torch.float32, local_files_only=True
        )
    except Exception as e:
        report["note"] = "DiffusionPipeline.from_pretrained failed: {}".format(e)
        return report

    report["source"] = path
    report["scheduler_class"] = type(pipe.scheduler).__name__
    try:
        pipe.scheduler.set_timesteps(num_steps, device="cpu")
        ts = [int(t) for t in pipe.scheduler.timesteps.tolist()]
    except TypeError:
        pipe.scheduler.set_timesteps(num_steps)
        ts = [int(t) for t in pipe.scheduler.timesteps.tolist()]
    report["sched_timesteps"] = ts
    report["match"] = ts == list(DEFAULT_TURBO_TIMESTEPS)
    if not report["match"]:
        report["note"] = (
            "MISMATCH: train DEFAULT_TURBO_TIMESTEPS={} but "
            "DiffusionPipeline({}).scheduler ({}) returned {}. "
            "Update training timesteps to match generation.".format(
                list(DEFAULT_TURBO_TIMESTEPS),
                path,
                report["scheduler_class"],
                ts,
            )
        )
    # free heavy weights
    del pipe
    return report


class _FakeUNet(nn.Module):
    """Records (t, image_embeds) for each call — proves loop updates embeds."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.config = type("C", (), {"in_channels": 4, "time_cond_proj_dim": None})()

    def forward(
        self,
        sample,
        timestep,
        encoder_hidden_states=None,
        timestep_cond=None,
        cross_attention_kwargs=None,
        added_cond_kwargs=None,
        return_dict=False,
    ):
        t_int = (
            int(timestep.reshape(-1)[0].item())
            if torch.is_tensor(timestep)
            else int(timestep)
        )
        emb = None if added_cond_kwargs is None else added_cond_kwargs.get("image_embeds")
        # unwrap list (IP-Adapter convention)
        if isinstance(emb, (list, tuple)):
            emb0 = emb[0]
        else:
            emb0 = emb
        # Production contract: (B, num_images=1, 1024) — never 1D (1024,)
        if emb0 is not None:
            assert emb0.ndim == 3 and emb0.shape[-1] == 1024, (
                "UNet image_embeds must be (B,1,1024), got {}".format(tuple(emb0.shape))
            )
        self.calls.append(
            {
                "t": t_int,
                "has_embeds": emb0 is not None,
                "emb_shape": list(emb0.shape) if emb0 is not None else None,
                "emb_mean": float(emb0.float().mean().cpu()) if emb0 is not None else None,
                "emb_norm": float(emb0.float().reshape(-1).norm().cpu())
                if emb0 is not None
                else None,
                "emb_id": id(emb0) if emb0 is not None else None,
            }
        )
        return (torch.zeros_like(sample),)


class _FakeScheduler:
    def __init__(self, timesteps):
        self.timesteps = torch.tensor(list(timesteps), dtype=torch.long)
        self.order = 1
        self.config = type("C", (), {"num_train_timesteps": 1000})()

    def scale_model_input(self, sample, t):
        return sample

    def step(self, model_output, timestep, sample, **kwargs):
        return (sample,)


class _FakePipe:
    """Minimal host for the real generate_ip_adapter_embeds denoise loop."""

    def __init__(self, timesteps):
        self.unet = _FakeUNet()
        self.scheduler = _FakeScheduler(timesteps)
        self._execution_device = torch.device("cpu")
        self._guidance_scale = 0.0
        self._guidance_rescale = 0.0
        self._clip_skip = None
        self._cross_attention_kwargs = None
        self._denoising_end = None
        self.text_encoder_2 = None
        self.vae = None
        self.watermark = None
        self.image_processor = None

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1 and self._guidance_scale is not None

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def guidance_rescale(self):
        return self._guidance_rescale

    @property
    def clip_skip(self):
        return self._clip_skip

    @property
    def cross_attention_kwargs(self):
        return self._cross_attention_kwargs

    @property
    def denoising_end(self):
        return self._denoising_end

    def check_inputs(self, *args, **kwargs):
        return None

    def encode_prompt(self, **kwargs):
        # (prompt_embeds, neg, pooled, neg_pooled)
        pe = torch.zeros(1, 77, 2048)
        pooled = torch.zeros(1, 1280)
        return pe, pe.clone(), pooled, pooled.clone()

    def prepare_latents(self, batch, channels, h, w, dtype, device, generator, latents):
        if latents is not None:
            return latents.to(device=device, dtype=dtype)
        return torch.zeros(batch, channels, h // 8, w // 8, device=device, dtype=dtype)

    def prepare_extra_step_kwargs(self, generator, eta):
        return {}

    def _get_add_time_ids(self, *args, **kwargs):
        return torch.zeros(1, 6)

    @contextmanager
    def progress_bar(self, total=None):
        class _P:
            def update(self, *a, **k):
                pass

        yield _P()

    def maybe_free_model_hooks(self):
        pass


def test_real_generate_ip_adapter_embeds_loop():
    """Call the ACTUAL generate_ip_adapter_embeds with FakeUNet/FakeScheduler."""
    from models.recon_sdxl_pipeline import generate_ip_adapter_embeds

    timesteps = list(DEFAULT_TURBO_TIMESTEPS)
    pipe = _FakePipe(timesteps)
    pipe.generate_ip_adapter_embeds = generate_ip_adapter_embeds.__get__(pipe)

    fn_calls = []

    def embeds_fn(i, t):
        t_int = int(t.reshape(-1)[0].item()) if torch.is_tensor(t) else int(t)
        # (B,1,1024) — same contract as production generate_dynamic
        emb = torch.full((1, 1, 1024), float(i + 1) * 0.1)
        fn_calls.append({"step": int(i), "t": t_int, "tag": float(i + 1) * 0.1})
        return emb

    # Patch retrieve_timesteps used inside the bound method's global scope
    import models.recon_sdxl_pipeline as rpipe

    def _fake_retrieve(scheduler, num_inference_steps, device, timesteps=None, **kwargs):
        ts = scheduler.timesteps.to(device)
        return ts, len(ts)

    old = getattr(rpipe, "retrieve_timesteps", None)
    rpipe.retrieve_timesteps = _fake_retrieve
    try:
        out = pipe.generate_ip_adapter_embeds(
            prompt="",
            ip_adapter_embeds_fn=embeds_fn,
            num_inference_steps=4,
            guidance_scale=0.0,
            height=64,
            width=64,
            output_type="latent",
            return_dict=False,
        )
    finally:
        if old is not None:
            rpipe.retrieve_timesteps = old

    assert len(fn_calls) == 4, "embeds_fn calls={}".format(fn_calls)
    assert len(pipe.unet.calls) == 4, "unet calls={}".format(pipe.unet.calls)
    # callback before each UNet; same t; embeds match step tags
    for i in range(4):
        assert fn_calls[i]["step"] == i
        assert pipe.unet.calls[i]["t"] == fn_calls[i]["t"]
        assert pipe.unet.calls[i]["t"] == timesteps[i]
        assert pipe.unet.calls[i]["has_embeds"]
        assert abs(pipe.unet.calls[i]["emb_mean"] - fn_calls[i]["tag"]) < 1e-5, (
            pipe.unet.calls[i],
            fn_calls[i],
        )
    # distinct embeds across steps
    means = [c["emb_mean"] for c in pipe.unet.calls]
    assert len(set(round(m, 5) for m in means)) == 4
    return {
        "fn_calls": fn_calls,
        "unet_ts": [c["t"] for c in pipe.unet.calls],
        "unet_emb_means": means,
        "out_ok": out is not None,
    }


def main():
    B = 4
    z_e = torch.randn(B, 1024)
    f_e = torch.randn(B, 6, 25, 10)
    print("=== R12 smoke ===")

    # --- γ init ---
    g0 = 0.01
    inv = softplus_inv(g0)
    soft = float(F.softplus(torch.tensor([inv])))
    print("gamma_init={} softplus_inv={:.6f} softplus(inv)={:.6f}".format(g0, inv, soft))
    assert abs(soft - g0) < 1e-5

    cond = DynamicCond(mode="dynamic", gamma_init=0.01)
    scale_sp = float(F.softplus(cond.gamma_scale).detach())
    print("DynamicCond softplus(gamma_scale)={:.6f} (want ≈0.01)".format(scale_sp))
    assert abs(scale_sp - 0.01) < 1e-4
    f_prime = torch.randn(B, 6, 512)
    with torch.no_grad():
        _hl, gamma, attn = cond(f_prime, t=torch.full((B,), 500))
    print(
        "OK gamma init: softplus(scale)={:.4f} mean_gamma≈{:.4f} static_gamma={:.4f}".format(
            scale_sp,
            float(gamma.detach().mean()),
            float(cond.static_gamma.detach()),
        )
    )
    assert torch.allclose(attn.sum(-1), torch.ones(B), atol=1e-4)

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
        assert h.shape == (B, 1024)
        emb = pack_ip_adapter_embeds(h)
        assert emb.shape == (B, 1, 1024)
        print("OK", mode, "h", tuple(h.shape))

    m = build_r12_model("r12_4a", freeze_global=False, freeze_local_encoder=False)
    m.eval()
    with torch.no_grad():
        h, aux = m(z_e, f_e, t=torch.tensor([999] * B))
    assert torch.allclose(h, aux["h_g"], atol=1e-5)
    print("OK r12_4a gamma0 identity")

    m = build_r12_model("r12_3", freeze_global=False, freeze_local_encoder=False)
    m.eval()
    with torch.no_grad():
        h_g = m.global_embed(z_e)
        fp = m.encode_local(f_e)
        h_a, _ = m.fuse_cached(h_g, fp, t=torch.full((B,), 999))
        h_b, _ = m(z_e, f_e, t=torch.full((B,), 999))
    assert torch.allclose(h_a, h_b, atol=1e-5)
    print("OK fuse_cached matches forward")

    with torch.no_grad():
        hs = [
            m(z_e, f_e, t=torch.full((B,), tv))[0]
            for tv in DEFAULT_TURBO_TIMESTEPS
        ]
    assert (hs[0] - hs[-1]).abs().mean().item() > 1e-8
    print("OK dynamic varies with t")

    m4b = build_r12_model("r12_4b", freeze_global=False, freeze_local_encoder=False)
    m4b.eval()
    with torch.no_grad():
        h0, _ = m4b(z_e, f_e, t=torch.full((B,), 999))
        h1, _ = m4b(z_e, f_e, t=torch.full((B,), 249))
    assert torch.allclose(h0, h1, atol=1e-5)
    print("OK r12_4b t-invariant")

    # lightweight standalone mock (still useful)
    unet_calls = []
    tags = []

    def embeds_fn(i, t):
        emb = torch.full((1, 1, 1024), float(i + 1))
        tags.append(float(i + 1))
        return emb

    _mock_denoise_loop(embeds_fn, list(DEFAULT_TURBO_TIMESTEPS), unet_calls)
    assert len(unet_calls) == 4
    assert all(c.get("emb_mean") is not None for c in unet_calls)
    print("OK standalone mock loop 4 steps (B,1,1024)")

    # --- REAL generate_ip_adapter_embeds + FakeUNet (requires diffusers) ---
    try:
        import diffusers  # noqa: F401
        has_diffusers = True
    except Exception:
        has_diffusers = False
    if has_diffusers:
        real_rep = test_real_generate_ip_adapter_embeds_loop()
        print(
            "OK real generate_ip_adapter_embeds: unet_ts={} emb_means={}".format(
                real_rep["unet_ts"], real_rep["unet_emb_means"]
            )
        )
    else:
        print(
            "WARN: skip real generate_ip_adapter_embeds test "
            "(no diffusers here; run on server LVBP env)"
        )

    # --- Scheduler from real DiffusionPipeline (same as generator) ---
    sched_rep = check_turbo_scheduler_timesteps(4)
    print(
        "scheduler: class={} source={} train={} sched={} match={}".format(
            sched_rep.get("scheduler_class"),
            sched_rep.get("source"),
            sched_rep.get("train_timesteps"),
            sched_rep.get("sched_timesteps"),
            sched_rep.get("match"),
        )
    )
    if sched_rep.get("note"):
        print("NOTE:", sched_rep["note"])
    if sched_rep.get("match") is False:
        raise AssertionError(sched_rep["note"])
    if sched_rep.get("match") is True:
        print("OK train timesteps == real DiffusionPipeline scheduler timesteps")
    else:
        print(
            "WARN: set SDXL_TURBO_PATH to verify scheduler; train uses",
            DEFAULT_TURBO_TIMESTEPS,
        )

    print("ALL R12 SMOKE PASSED")
    print(
        "SUMMARY gamma softplus(scale)={:.6f} softplus_inv(0.01)={:.6f}".format(
            scale_sp, inv
        )
    )


if __name__ == "__main__":
    main()
