# R12 Interface Alignment Plan

**Goal:** Global EEG \(h_g\) as fixed semantic base + 6-window \(F'_E\) as **per-SDXL-step** residual condition via IP-Adapter.  
**Do not** revive ATM-style diffusion prior.  
**R10-A/B/C** stay feature-level controls; **R12.3** is the full dynamic rebuild.

---

## 1. Tensor contract (reuse current cache + R10 encoder)

| Symbol | Shape | Source today | R12 role |
|--------|-------|--------------|----------|
| `F_E` | `(B,6,25,10)` | `eeg_*.pt` cache | Input to Global-Local Transformer |
| `Z_E` (encoder) | `(B,512)` | R10 `encode()` CLS | Global branch before CLIP head |
| `F'_E` | `(B,6,512)` | R10 residual windows | Keys/Values for step-wise attn |
| `h_g` | `(B,1024)` | `MLP_g(Z_E)` / `fuse.head(Z_E)` | Fixed IP-Adapter base |
| `Z_{L,t}` | `(B,512)` | `Attn(t, F'_E)` **new** | Step-local pool |
| `h_{L,t}` | `(B,1024)` | `MLP_L(Z_{L,t})` **new** | Local residual in CLIP space |
| `h_t` | `(B,1024)` | `h_g + γ_t · h_{L,t}` | **Per-step** IP-Adapter embed |

Notes:

- Cached Stage1 `z_e` is already `(B,1024)` L2 CLIP-aligned; R10 **replaces** that path for reconstruction with CLS@512 → head@1024. Keep Stage1 encoder frozen; only train temporal + heads.
- Image side stays current MultiFreq+D2 cache (doc “⑨” policy = fixed image tower; do **not** retrain retrieval in R12).
- Prefer `image_clip_vit_h_raw.pt` for MSE losses (R8); never fake `*32`.

---

## 2. What current SDXL code does (gap)

### Stock path (`recon_sdxl_generator.Generator4Embeds`)

1. Build `emb` once: `(B,1,1024)`.
2. Call `pipe(..., ip_adapter_image_embeds=[emb])` once.
3. Embeddings stay **constant** for all Turbo steps (default 4).

### Custom loop (`models/recon_sdxl_pipeline.py`)

Denoise loop already passes `added_cond_kwargs["image_embeds"]` **every** UNet call:

```text
for i, t in enumerate(timesteps):
    added_cond_kwargs["image_embeds"] = [image_embeds]  # currently fixed tensor
    noise_pred = self.unet(..., added_cond_kwargs=added_cond_kwargs)
```

IP-Adapter attn processors read `image_embeds` from `added_cond_kwargs` on **each** forward.  
→ **Per-step update is possible** by recomputing `image_embeds = h_t` inside that loop before `unet(...)`.

**Gap:** no module computes `h_t = f(h_g, F'_E, t)` yet; R10-D `generate_dual` only blends once.

---

## 3. Recommended engineering path (minimal surface)

### A. New module `models/recon_dynamic_cond.py` (not prior)

```text
TimeEmbed(t) → Q
F'_E → K,V
Z_L,t = Attn
h_L,t = MLP_L(Z_L,t)
γ_t = softplus(MLP_γ(e_t)) or sigmoid  # init small
h_t = normalize(h_g + γ_t * h_L,t)     # optional L2 for IP-Adapter
```

Also return `attn_weights (B,6)` for diagnostics.

### B. Generator API

```text
generate_dynamic(h_g, f_prime, cond_module, steps=4, ...)
  for t in timesteps:
      h_t, attn = cond_module(h_g, f_prime, t)
      added_cond_kwargs["image_embeds"] = [pack(h_t)]  # (B,1,1024) or CFG pair
      unet(...)
```

Prefer extending **custom** `recon_sdxl_pipeline` loop (already step-explicit) over hacking stock `__call__` + `callback_on_step_end` (callbacks do not cleanly rewrite IP embeds in all Diffusers versions).

### C. CFG / Turbo

Current Turbo path uses `guidance_scale=0.0` → **no** neg/pos cat. Keep that for R12.1–R12.3 so `image_embeds` stays `(B,1024)` / `(B,1,1024)` without zero-neg concat complexity.

### D. Shape rule (unchanged)

Always feed IP-Adapter `(B, 1, 1024)` via `_as_ip_adapter_embeds` (or squeezed `(B,1024)` then list-wrap as pipeline expects). Never bare `(1024,)`.

---

## 4. Experiment map → code modes

| Exp | Formula | SDXL? | Code hook |
|-----|---------|-------|-----------|
| R12.1 | `h = h_g` | Yes (once) | existing `generate(h_g)` |
| R12.2 | `h = h_g + γ MLP(AttnPool(F'_E))` static | Yes (once) | like R10-C / dual blend |
| R12.3 | `h_t = h_g + γ_t MLP(Attn(F'_E,t))` | Yes (**per step**) | `generate_dynamic` |
| R12.4a | force `γ_t=0` | Yes | ablate |
| R12.4b | replace Attn(t) by AttnPool (no t) | Yes | ablate |
| R10-A/B/C | feature Cos/MSE only | No | keep `recon_train_temporal` |

Shared: same `F'_E` encoder ckpt, same `noise_manifest` / SDXL seeds, same Turbo steps.

---

## 5. Training (feature-level first)

1. Freeze Stage1 EEG encoder; train R10-style Global-Local Transformer + `MLP_g`.
2. Train `DynamicCond` with targets on **unit** CLIP (`z_i_norm`) and/or raw MSE (R8 winner).
3. Multi-t supervision: sample several `t` per batch; optional diversity penalty on attn across `t` (later).
4. Select by val Cos of `h_g` and of `h_t` (mean over t); gate SDXL on R12.3 only after feature + attn-dynamics checks.

Diagnostics (required before claiming “dynamic works”):

- `attn(t)` heatmap over 6 windows vs step index  
- `‖γ_t h_{L,t}‖ / ‖h_g‖`  
- cos(`h_t`, `h_g`) and cos(`h_t`, `Z_I`)  
- R12.3 vs R12.1 / R12.2 MindEye table  

---

## 6. Explicit non-goals this round

- No new diffusion prior (`recon_prior.py` modes).  
- No full SDXL for R10-A/B/C.  
- No changing MultiFreq image tower mid-ablation.  
- No assuming early/late windows map to fixed denoising phases a priori.

---

## 7. Implementation order (after this plan is approved)

1. `DynamicCond` module + unit tests (shapes, γ init≈0, attn sums to 1).  
2. `generate_dynamic` on custom pipeline loop.  
3. Train script `recon_train_r12.py` (12.1 feature / 12.2 static / 12.3 dynamic).  
4. `run_recon_exp_r12.sh` + diagnose attn dumps.  
5. SDXL only for 12.1 / 12.2 / 12.3 (+ 12.4 ablations).
