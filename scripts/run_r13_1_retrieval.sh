#!/usr/bin/env bash
# R13.1: retrain EEG encoder with frozen OpenCLIP ViT-H image supervision.
# Keeps MultiFreq+D2+RN50 Stage1 untouched (control). Does NOT run SDXL.
#
# Same EEG side as recon Stage1: win6_uneq_conv k=10, seed=21, full 63 ch.
# Image side: raw RGB → OpenCLIP ViT-H/14 (same as IP-Adapter).
#
# Usage:
#   bash scripts/run_r13_1_retrieval.sh
#   SUBJECTS=1 CUDA_VISIBLE_DEVICES=0 bash scripts/run_r13_1_retrieval.sh   # smoke
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOGDIR="$ROOT/logs/r13_1"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

EEG="${EEG_TEMPORAL:-win6_uneq_conv}"
K="${EEG_POOL_LEN:-10}"
SEED="${RECON_SEED:-21}"
SUBJECTS="${SUBJECTS:-1-10}"
EPOCH="${EPOCH:-}"          # empty = main_eeg default (200)
CLIP_PT="${CLIP_FEATURE_PT:-$ROOT/logs/recon_cache/features/image_clip_vit_h.pt}"
TAG="r13_clip_eeg_${EEG}_k${K}_s${SEED}"

echo "=== R13.1 CLIP retrieval start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "image=OpenCLIP ViT-H/14 | eeg=$EEG k=$K seed=$SEED subjects=$SUBJECTS" | tee -a "$SUMMARY"
echo "clip_pt=$CLIP_PT" | tee -a "$SUMMARY"
echo "CURRENT=${TAG}" > "$STATUS"
echo "running" > "$LOGDIR/STATUS.txt"

# 1) ensure CLIP image cache (same encoder as recon / IP-Adapter)
python scripts/r13_ensure_clip_cache.py --out_dir "$(dirname "$CLIP_PT")" 2>&1 \
  | tee "$LOGDIR/clip_cache.log"
if [ ! -f "$CLIP_PT" ]; then
  echo "ERROR: missing $CLIP_PT" | tee -a "$SUMMARY"
  echo "failed" > "$STATUS"
  exit 1
fi

# 2) train EEG ↔ CLIP bidirectional contrastive (no MultiFreq / D2 / RN50)
EXTRA=()
if [ -n "$EPOCH" ]; then
  EXTRA+=(--epoch "$EPOCH")
fi

python main_eeg.py \
  --image_supervise clip \
  --clip_feature_pt "$CLIP_PT" \
  --eeg_temporal "$EEG" \
  --eeg_pool_len "$K" \
  --seeds "$SEED" \
  --subjects "$SUBJECTS" \
  "${EXTRA[@]}" \
  2>&1 | tee "$LOGDIR/train_${TAG}.log"

echo "----- metrics -----" | tee -a "$SUMMARY"
grep -A 30 "All metrics (selected by validation set)" "$LOGDIR/train_${TAG}.log" \
  | tee -a "$SUMMARY" || true

CKPT_PARENT="$ROOT/logs/main_eeg.py/${TAG}"
# latest timestamp run under that tag
if [ -d "$CKPT_PARENT" ]; then
  LATEST="$(ls -1dt "$CKPT_PARENT"/*/ 2>/dev/null | head -n1 || true)"
  if [ -n "$LATEST" ]; then
    echo "$LATEST" > "$LOGDIR/ckpt_root.txt"
    echo "ckpt_root=$LATEST" | tee -a "$SUMMARY"
  else
    echo "$CKPT_PARENT" > "$LOGDIR/ckpt_root.txt"
    echo "ckpt_root=$CKPT_PARENT" | tee -a "$SUMMARY"
  fi
fi

echo "=== R13.1 DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "r13_1_done" > "$STATUS"
echo "View: bash scripts/show_r13_1.sh" | tee -a "$SUMMARY"
