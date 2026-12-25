# R14-0 — EEG temporal information retention / decay diagnosis

**Independent of R13 SDXL.** Writes only `logs/r14_0/`. Does not retrain Stage1 or touch R12/R13 runners.

## Questions

1. After 25 spatial filters, do 250 time points still vary?
2. Are the 6 unequal windows distinct?
3. Do windows contribute differently to visual-semantic prediction?
4. Does local conv (+ optional Transformer) shrink temporal differences (A→B→C)?

## Outputs

| File | Content |
|------|---------|
| `temporal_response.png` | \|Fs\| over 250 steps |
| `temporal_similarity.png` | time-point cos heatmap |
| `window_similarity.png` | 6×6 window cos (stage B) |
| `window_ablation.csv` | keep/drop window metrics (VAL) |
| `stage_similarity.png` | A/B/(C) off-diag cos |
| `diagnosis_summary.csv` | all scalar metrics |

## Protocol

- Fit/diagnostics on **train** subset; E3 metrics on **val** (5% of train). **No test set.**
- Default image space for E3: **MultiFreq RN50** (`IMAGE_SPACE=multifreq`).
- Optional CLIP probe: `IMAGE_SPACE=clip`.
- Stage C needs `--r10_ckpt` (R10-A / R12 local backbone); skipped if missing.

## Run

```bash
# parallel to R13 SDXL — pick a free GPU
mkdir -p logs/r14_0
nohup env CUDA_VISIBLE_DEVICES=3 bash scripts/run_r14_0.sh \
  > logs/r14_0/nohup.out 2>&1 &

tail -f logs/r14_0/nohup.out
bash scripts/show_r14_0.sh
```

Optional:

```bash
SUBJECT=1 IMAGE_SPACE=clip CUDA_VISIBLE_DEVICES=3 bash scripts/run_r14_0.sh
CKPT_ROOT=logs/main_eeg.py/r13_clip_nL2_t0p07_.../<ts> IMAGE_SPACE=clip bash scripts/run_r14_0.sh
```
