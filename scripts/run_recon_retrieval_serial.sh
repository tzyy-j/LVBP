#!/usr/bin/env bash
# Stage1: retrieval once = image 2.6.a (10LF+6HF + D2 λ=1) + EEG 4.7 (win6_uneq_conv)
# Logs: logs/recon_prep/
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
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY_retrieval.txt"
STATUS="$LOGDIR/STATUS_retrieval.txt"

CFG="rgb_disk_lf10_hf6"
FUSION="dyn_ctx"
LAM="1.0"
EEG="win6_uneq_conv"
K="10"
SEED="${RECON_SEED:-21}"
ld_tag="$(echo "$LAM" | tr '.' 'p')"
TAG="retrieval_${CFG}_${FUSION}_ld${ld_tag}_eeg_${EEG}_k${K}_s${SEED}"

echo "=== recon Stage1 retrieval start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "image=2.6.a $CFG + D2 λ=$LAM | eeg=4.7 $EEG k=$K seed=$SEED" | tee -a "$SUMMARY"
echo "CURRENT=${TAG}" > "$STATUS"
echo "running" > "$LOGDIR/STATUS.txt"

# features for 2.6.a should already exist; skip if present
python preprocess/process_image.py --config "$CFG" 2>&1 | tee "$LOGDIR/extract_${CFG}.log"

python main_eeg.py \
  --freq_config "$CFG" \
  --fusion_mode "$FUSION" \
  --lambda_dyn "$LAM" \
  --eeg_temporal "$EEG" \
  --eeg_pool_len "$K" \
  --seeds "$SEED" \
  2>&1 | tee "$LOGDIR/train_${TAG}.log"

echo "----- metrics -----" | tee -a "$SUMMARY"
grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${TAG}.log" | tee -a "$SUMMARY" || true

# record latest ckpt folder for cache stage
CKPT_PARENT="$ROOT/logs/main_eeg.py/${CFG}_${FUSION}_ld${ld_tag}_eeg_${EEG}_k${K}_s${SEED}"
echo "$CKPT_PARENT" > "$LOGDIR/ckpt_root.txt"
echo "ckpt_root=$CKPT_PARENT" | tee -a "$SUMMARY"

echo "=== Stage1 retrieval DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "retrieval_done" > "$STATUS"
echo "View: bash scripts/show_recon_prep_retrieval.sh" | tee -a "$SUMMARY"
