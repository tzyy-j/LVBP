#!/usr/bin/env bash
# Fair MultiFreq control for R13: same EEG + same L2/temp loss as R13.1,
# but image side = MultiFreq + D2 + RN50 (historical Stage1 image path).
# Re-trains so performance deltas can be attributed to image supervise space.
#
# Usage:
#   bash scripts/run_r13_control_multifreq.sh
#   SUBJECTS=1 EPOCH=5 bash scripts/run_r13_control_multifreq.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOGDIR="$ROOT/logs/r13_control"
mkdir -p "$LOGDIR"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

CFG="${FREQ_CONFIG:-rgb_disk_lf10_hf6}"
FUSION="${FUSION_MODE:-dyn_ctx}"
LAM="${LAMBDA_DYN:-1.0}"
EEG="${EEG_TEMPORAL:-win6_uneq_conv}"
K="${EEG_POOL_LEN:-10}"
SEED="${RECON_SEED:-21}"
SUBJECTS="${SUBJECTS:-1-10}"
EPOCH="${EPOCH:-}"
TEMP="${CONTRASTIVE_TEMP:-0.07}"
ld_tag="$(echo "$LAM" | tr '.' 'p')"
t_tag="$(echo "$TEMP" | tr '.' 'p')"
TAG="${CFG}_${FUSION}_ld${ld_tag}_eeg_${EEG}_k${K}_nL2_t${t_tag}_s${SEED}"

echo "=== R13 MultiFreq control start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "image=$CFG + $FUSION λ=$LAM | eeg=$EEG | loss=L2+temp=$TEMP | subjects=$SUBJECTS" | tee -a "$SUMMARY"
echo "CURRENT=${TAG}" > "$STATUS"
echo "running" > "$LOGDIR/STATUS.txt"

EXTRA=()
if [ -n "$EPOCH" ]; then
  EXTRA+=(--epoch "$EPOCH")
fi

python main_eeg.py \
  --image_supervise multifreq \
  --freq_config "$CFG" \
  --fusion_mode "$FUSION" \
  --lambda_dyn "$LAM" \
  --eeg_temporal "$EEG" \
  --eeg_pool_len "$K" \
  --seeds "$SEED" \
  --subjects "$SUBJECTS" \
  --normalize_embeds 1 \
  --contrastive_temp "$TEMP" \
  "${EXTRA[@]}" \
  2>&1 | tee "$LOGDIR/train_${TAG}.log"

grep -A 30 "Test metrics (select.pth" "$LOGDIR/train_${TAG}.log" | tee -a "$SUMMARY" || true

CKPT_PARENT="$ROOT/logs/main_eeg.py/${TAG}"
if [ -d "$CKPT_PARENT" ]; then
  LATEST="$(ls -1dt "$CKPT_PARENT"/*/ 2>/dev/null | head -n1 || true)"
  echo "${LATEST:-$CKPT_PARENT}" > "$LOGDIR/ckpt_root.txt"
fi

echo "=== R13 control DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "control_done" > "$STATUS"
