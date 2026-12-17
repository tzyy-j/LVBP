#!/usr/bin/env bash
# Stage2: cache Z_E / F_E / CLIP ViT-H Z_I once (shared by R1/R2)
# Logs: logs/recon_prep/ + features in logs/recon_cache/features/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOGDIR="$ROOT/logs/recon_prep"
FEATDIR="$ROOT/logs/recon_cache/features"
mkdir -p "$LOGDIR" "$FEATDIR"
SUMMARY="$LOGDIR/SUMMARY_cache.txt"
STATUS="$LOGDIR/STATUS_cache.txt"

if [ -n "${RECON_CKPT_ROOT:-}" ]; then
  CKPT_ROOT="$RECON_CKPT_ROOT"
elif [ -f "$LOGDIR/ckpt_root.txt" ]; then
  CKPT_ROOT="$(cat "$LOGDIR/ckpt_root.txt")"
else
  CKPT_ROOT="$ROOT/logs/main_eeg.py/rgb_disk_lf10_hf6_dyn_ctx_ld1p0_eeg_win6_uneq_conv_k10_s21"
fi

echo "=== recon Stage2 cache start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "ckpt_root=$CKPT_ROOT" | tee -a "$SUMMARY"
echo "CURRENT=cache_features" > "$STATUS"

python scripts/recon_cache_features.py \
  --ckpt_root "$CKPT_ROOT" \
  --out_dir "$FEATDIR" \
  2>&1 | tee "$LOGDIR/cache_features.log"

echo "=== Stage2 cache DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "cache_done" > "$STATUS"
ls -lh "$FEATDIR" | tee -a "$SUMMARY"
echo "View: bash scripts/show_recon_prep_cache.sh" | tee -a "$SUMMARY"
