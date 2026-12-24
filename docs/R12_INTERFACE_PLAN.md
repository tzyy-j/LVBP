# R12 Interface & Experiment Plan (implemented)

**Hypothesis:** Global EEG \(h_g\) supplies stable image semantics; six-window local EEG supplies **denoising-step–dependent** residual via IP-Adapter.  
**Non-goals:** no diffusion prior; no SDXL finetune; do not overwrite R1–R11 logs/ckpts.

Core formula:

\[
h_t = h_g + \gamma_t\, h_{L,t}
\]

---

## 1. Tensor contract

| Symbol | Shape | Source | Role |
|--------|-------|--------|------|
| \(Z_E\) | `(B,1024)` | Stage1 cache `eeg_*.pt` **z_e** | Global input (same as R8.2) |
| \(F_E\) | `(B,6,25,10)` | Stage1 cache **f_e** | Local raw windows |
| \(F'_E\) | `(B,6,512)` | R10 `encode()` residual windows | Local tokens (not R10 CLS) |
| \(h_g\) | `(B,1024)` | R8.2 `MLPFromZE` / Global Head | Fixed IP base |
| \(h_{L,t}\) | `(B,1024)` | `DynamicCond` | Local residual |
| \(h_t\) | `(B,1024)` | \(h_g+\gamma_t h_{L,t}\) | Per-step IP-Adapter (L2 at inject) |

**Critical:** Global branch must **not** use R10 Transformer CLS as \(Z_E\).

CLIP targets: same as R8.2 — `image_clip_vit_h_raw.pt` for MSE (never fake `*32`).

Default Turbo timesteps (training + diagnostics): `(999, 749, 499, 249)`.

---

## 2. Experiments

| Exp | Global MLP | Local \(F'_E\) | Time-step attn | Residual |
|-----|------------|----------------|----------------|----------|
| R12.1 | ✓ (R8.2) | ✗ | ✗ | \(h_t=h_g\) |
| R12.2 | ✓ | ✓ | ✗ (static) | \(h_g+\gamma h_L\) |
| R12.3 | ✓ | ✓ | ✓ dynamic Q(t) | \(h_g+\gamma_t h_{L,t}\) |
| R12.4-A | ✓ | ✓ (present) | ✓ but \(\gamma_t=0\) | \(=h_g\) |
| R12.4-B | ✓ | ✓ | fixed Q (no t) | static residual |

Evidence chain (paper): R12.2>R12.1 → local helps; R12.3>R12.2 → dynamics help; R12.4-A≈R12.1 → residual used; R12.4-B≺R12.3 → gain from \(t\)-conditioning.

---

## 3. Code map

| File | Role |
|------|------|
| `models/recon_dynamic_cond.py` | `DynamicCond`, `R12Model`, pack helpers |
| `models/recon_temporal.py` | R10 backbone reused via `encode()` only |
| `models/recon_sdxl_pipeline.py` | `ip_adapter_embeds_fn` **per denoise step** |
| `scripts/recon_sdxl_generator.py` | `generate_dynamic` + `enable_custom_ip_loop` |
| `scripts/recon_train_r12.py` | Feature-level train / R12.1 export |
| `scripts/recon_generate_r12.py` | Unified SDXL generate + step diagnostics |
| `scripts/recon_smoke_test_r12.py` | Shapes / γ=0 / t-invariance |
| `scripts/run_recon_exp_r12.sh` | Feature runner |
| `scripts/run_recon_sdxl_r12.sh` | SDXL runner |
| `scripts/show_recon_exp_r12_results.sh` | Feature table |

Init: Global Head ← R8.2 ckpt (frozen); Local backbone ← R10-A ckpt (frozen); train `DynamicCond` only (MSE to raw CLIP).  
Dynamic \(\gamma\): `gamma_scale = softplus_inv(0.01)` so `softplus(gamma_scale)≈0.01`, then \(\gamma_t=\sigma(\mathrm{MLP}_\gamma(e_t))\cdot\mathrm{softplus}(\texttt{gamma\_scale})\).  
Static \(\gamma\): parameter `0.01` directly.  
**R12.4-A:** do not retrain — `--clone_from` R12.3 `model_best_semantic.pth`, then force \(\gamma_t=0\) at forward.  
Generate: cache \(h_g,F'_E\) once; each step only `fuse_cached` / DynamicCond.  

Smoke (`recon_smoke_test_r12.py`):
- γ softplus-inv init; fuse_cached; modes / 4a / 4b.
- **Real** `generate_ip_adapter_embeds` + FakeUNet (4 calls, embeds updated before each UNet).
- Scheduler via `DiffusionPipeline.from_pretrained(SDXL_TURBO_PATH)` (same as generator), not a hard-coded Euler class.

---

## 4. SDXL step loop (required)

Do **not** use stock one-shot `ip_adapter_image_embeds` for R12.3.

```text
h_g = global_head(Z_E)          # once
for i, t in enumerate(scheduler_timesteps):  # real Turbo t
    h_L,t, γ_t, attn = DynamicCond(F'_E, t)
    h_t = h_g + γ_t * h_L,t
    added_cond_kwargs["image_embeds"] = [pack(h_t)]  # list of (B,1,1024); never bare (1024,)
    unet(...)
```

Turbo: `guidance_scale=0.0`, empty text, same `sdxl_seed` protocol as R4.5/R10-D.

**Shape rule:** IP embeds must be `(B,1,1024)` end-to-end (`generate_dynamic` / pipeline). Squeezing to `(1024,)` causes ImageProjection `LayerNorm` crash `[1024,4,2]`.

---

## 5. Diagnostics (required before claiming dynamics)

Per step: scheduler `t`, attn `(6,)`, \(\|h_g\|\), \(\|h_{L,t}\|\), \(\gamma_t\), \(\|\gamma_t h_{L,t}\|/\|h_g\|\), cos\((h_t,h_g)\), pairwise cos across steps.

If attn identical across steps or residual≈0 → do not claim dynamic scheduling.

---

## 6. Run order

1. Smoke: `python scripts/recon_smoke_test_r12.py`
2. Feature: `bash scripts/run_recon_exp_r12.sh`
3. Read diag / `show_recon_exp_r12_results.sh`
4. Subject-1 few images → Subject-1 full → 10 subjects only for winners
