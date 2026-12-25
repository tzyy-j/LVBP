# R13 — Unify retrieval & reconstruction on raw-image CLIP space

## Motivation

R12 showed weak per-step dynamics and a **feature-space mismatch**:
Stage-1 EEG was aligned to MultiFreq+D2+RN50, while Stage-2 reconstruction
targets OpenCLIP ViT-H (IP-Adapter). R13 removes that bridge.

**Keep the old MultiFreq Stage-1 as the control.** Do not overwrite R12.

## Design

| Stage | Image side | EEG side | Loss / cond |
|-------|------------|----------|-------------|
| **Control** | MultiFreq + D2 + RN50 | `win6_uneq_conv` | bidirectional contrastive |
| **R13.1** | frozen OpenCLIP ViT-H (raw RGB) | same EEG encoder | EEG↔CLIP contrastive |
| **R13.2** | — | freeze R13.1; global `Z_E` | IP-Adapter proj → SDXL |
| **R13.3** | — | + static 6-window residual | fixed `h` all steps |
| **R13.4** | — | + timestep attention residual | `h_t = h_g + γ_t h_{L,t}` |
| **R13.5** | — | ablate `γ=0` / no `t` | vs R13.4 |

CLIP for retrieval **must match** the ViT-H used by SDXL IP-Adapter
(`ip-adapter_sdxl_vit-h`). Cache: `logs/recon_cache/features/image_clip_vit_h.pt`.

If global CLIP embed ≠ IP-Adapter expected conditioning, keep a **light projection
head** to `(B,1,1024)` — do not assume they are identical.

## Code map (this PR)

| File | Change |
|------|--------|
| `main_eeg.py` | `--image_supervise {multifreq,clip}`, `--clip_feature_pt`, `--subjects`; CLIP dataset + loss path; freeze unused image-fusion params; report 2-way |
| `scripts/r13_ensure_clip_cache.py` | Build / verify ViT-H image cache from Things-EEG keys |
| `scripts/run_r13_1_retrieval.sh` | End-to-end R13.1 runner |
| `scripts/show_r13_1.sh` | Status + metrics |
| `scripts/r13_export_eeg_features.py` | After R13.1: dump `Z_E` + `F_E` for R13.2+ |
| R12 / SDXL scripts | **untouched** |

## Loss / eval protocol (fixed before full run)

| Item | Setting |
|------|---------|
| Train embeds | L2-normalize **both** EEG and image |
| Temperature | `tau=0.07`, `logit_scale=1/tau` (CLI `--contrastive_temp`) |
| Model select | **Val Top-1 only** → `*_select.pth` |
| Test | evaluated **once** after training on `select.pth` |
| `best.pth` by Test | **removed** |
| 2-way | deterministic: neg = `(i+1) % B` |

Applies to **both** `--image_supervise clip` and `multifreq` so fair control
retrain uses the same loss (`scripts/run_r13_control_multifreq.sh`).

Log folder tag includes `nL2_t0p07` so these runs do not overwrite legacy unnormalized ckpts.

## Run order

```bash
# 0) Smoke (Subject 1, 5 epochs) — do this before 10-subj full run
SUBJECTS=1 EPOCH=5 bash scripts/run_r13_1_retrieval.sh
bash scripts/show_r13_1.sh

# 1) Full R13.1 (do not jump to SDXL)
bash scripts/run_r13_1_retrieval.sh

# Fair MultiFreq control (same L2+temp; optional but needed for attribution)
# SUBJECTS=1 EPOCH=5 bash scripts/run_r13_control_multifreq.sh
# bash scripts/run_r13_control_multifreq.sh

# 2) Merge-export Z_E + F_E (Sub1–2 + Sub3–10)
python scripts/r13_merge_export_features.py \
  --ckpt_a logs/main_eeg.py/r13_clip_nL2_t0p07_eeg_win6_uneq_conv_k10_s21/2026-12-24-12-51 \
  --subjects_a 1-2 \
  --ckpt_b logs/main_eeg.py/r13_clip_nL2_t0p07_eeg_win6_uneq_conv_k10_s21/2026-12-25-02-08 \
  --subjects_b 3-10

# 3) Feature-level R13.2→R13.5 (no SDXL yet)
CUDA_VISIBLE_DEVICES=2 bash scripts/run_recon_exp_r13.sh
bash scripts/show_recon_exp_r13_results.sh

# 4) SDXL smoke Sub1 (after feature training)
MODE=r13_2 SUBJECTS=1 MAX_IMAGES=8 CUDA_VISIBLE_DEVICES=2 bash scripts/run_recon_sdxl_r13.sh
MODE=r13_4 SUBJECTS=1 MAX_IMAGES=8 CUDA_VISIBLE_DEVICES=2 bash scripts/run_recon_sdxl_r13.sh
```

## R13.2–R13.5 reconstruction

| ID | What | Train |
|----|------|-------|
| **R13.2** | Global `Z_E` → light MLP → IP cond | train Global Head only |
| **R13.3** | + static 6-window residual | freeze Global; train local+static γ |
| **R13.4** | + timestep attention residual | freeze Global; train local+dynamic |
| **R13.5-A** | γ≡0 ablation of R13.4 | clone, no retrain |
| **R13.5-B** | static query (no t) | freeze Global; train local+static_query |

Architecture reuses `models/recon_dynamic_cond.py` (same as R12).  
**Difference:** features from R13.1 CLIP Stage1 (`logs/r13_cache/features`), **no** R8 RN50→CLIP bridge / no R10 MultiFreq local ckpt.

## Success criteria for R13.1

- Fair MultiFreq control (~76.5% Top-1) vs R13.1 CLIP (~30%) — retrieval gap attributed to image space.
- **Top-5** / deterministic **2-way** logged; Test only once on `select.pth`.
- Checkpoints under `logs/main_eeg.py/r13_clip_nL2_t0p07_eeg_win6_uneq_conv_k10_s21/<ts>/`.

## Caveat

CLIP retrieval Top-1 is much lower than MultiFreq; R13.2–5 test whether **unified CLIP space still helps recon** despite weak retrieval.
ViT-H **weight identity** with IP-Adapter should be verified before strong claims.
