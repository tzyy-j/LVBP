#!/usr/bin/env bash
# R14-0: temporal retention diagnosis (offline, no SDXL, no R13 overwrite).
# Safe to run in parallel with R13 SDXL — writes only logs/r14_0/.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=3 bash scripts/run_r14_0.sh
#   SUBJECT=1 CKPT_ROOT=... bash scripts/run_r14_0.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

SUBJECT="${SUBJECT:-1}"
CKPT_ROOT="${CKPT_ROOT:-}"
if [ -z "$CKPT_ROOT" ]; then
  if [ -f logs/recon_prep/ckpt_root.txt ]; then
    CKPT_ROOT="$(cat logs/recon_prep/ckpt_root.txt)"
  else
    CKPT_ROOT="$(ls -dt logs/main_eeg.py/rgb_disk_lf10_hf6_dyn_ctx_ld1p0_eeg_win6_uneq_conv_k10_s21/*/ 2>/dev/null | head -n1 || true)"
  fi
fi
if [ -z "$CKPT_ROOT" ] || [ ! -d "$CKPT_ROOT" ]; then
  echo "ERROR: set CKPT_ROOT to Stage1 select.pth folder"
  exit 1
fi

IMAGE_SPACE="${IMAGE_SPACE:-multifreq}"
MULTIFREQ_TAG="${MULTIFREQ_TAG:-MultiFreq_rgb_disk_lf10_hf6_RN50}"
R10_CKPT="${R10_CKPT:-logs/recon_exp_r8_r11/2026-12-24-03-37/R10-A/model_best_semantic.pth}"
MAX_SAMPLES="${MAX_SAMPLES:-1024}"
STAMP="$(date +%Y-%m-%d-%H-%M)"
OUT="logs/r14_0/${STAMP}_sub$(printf '%02d' "$SUBJECT")"
mkdir -p "$OUT" logs/r14_0

echo "$OUT" > logs/r14_0/CURRENT.txt
echo "running" > logs/r14_0/STATUS.txt
SUMMARY="$OUT/SUMMARY.txt"

echo "=== R14-0 start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "ckpt_root=$CKPT_ROOT" | tee -a "$SUMMARY"
echo "subject=$SUBJECT image_space=$IMAGE_SPACE out=$OUT" | tee -a "$SUMMARY"

EXTRA=()
if [ -f "$R10_CKPT" ]; then
  EXTRA+=(--r10_ckpt "$R10_CKPT")
  echo "stage_C=on r10=$R10_CKPT" | tee -a "$SUMMARY"
else
  echo "stage_C=off (no R10 ckpt)" | tee -a "$SUMMARY"
fi

python scripts/r14_0_temporal_diagnosis.py \
  --ckpt_root "$CKPT_ROOT" \
  --subject "$SUBJECT" \
  --out_dir "$OUT" \
  --image_space "$IMAGE_SPACE" \
  --multifreq_tag "$MULTIFREQ_TAG" \
  --max_samples "$MAX_SAMPLES" \
  --device cuda \
  "${EXTRA[@]}" \
  2>&1 | tee "$OUT/runner.log" | tee -a "$SUMMARY"

echo "=== R14-0 DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > logs/r14_0/STATUS.txt
echo "View: bash scripts/show_r14_0.sh" | tee -a "$SUMMARY"
