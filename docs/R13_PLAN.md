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

## Run order

```bash
# 1) R13.1 only (do not jump to SDXL)
bash scripts/run_r13_1_retrieval.sh
# smoke: SUBJECTS=1 EPOCH=5 bash scripts/run_r13_1_retrieval.sh

bash scripts/show_r13_1.sh

# 2) If Top-1 is competitive (~control ~80%), export features
python scripts/r13_export_eeg_features.py \
  --ckpt_root "$(cat logs/r13_1/ckpt_root.txt)"

# 3) Later: R13.2–R13.5 (not implemented until R13.1 clears)
```

## Success criteria for R13.1

- Val-selected mean **Top-1** competitive with MultiFreq control (~0.80).
- **Top-5** / **2-way** logged.
- Checkpoints under `logs/main_eeg.py/r13_clip_eeg_win6_uneq_conv_k10_s21/<ts>/`.
- Old control ckpts under `logs/main_eeg.py/rgb_disk_lf10_hf6_...` unchanged.

## Caveat

CLIP is semantic-heavy; PixCorr / SSIM may not rise even if CLIP alignment improves.
R13 tests whether removing RN50→CLIP conversion helps **semantic** consistency first.
