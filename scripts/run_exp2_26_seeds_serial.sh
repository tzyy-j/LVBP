#!/usr/bin/env bash
# Exp2 multi-seed for 2.6.a = rgb_disk_lf10_hf6 + D2 lambda=1.0
# Default seeds: 42 2026 (seed 21 already done elsewhere)
# Skips a seed if its train log already contains final AVG top_1_acc.
# Logs: logs/exp2_26_seeds/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOGDIR="$ROOT/logs/exp2_26_seeds"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

CFG="rgb_disk_lf10_hf6"
FUSION="dyn_ctx"
LAM="1.0"
SEEDS="${EXP2_26_SEEDS:-42 2026}"

echo "=== Exp2-2.6.a multi-seed start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES seeds=[$SEEDS] ===" | tee -a "$SUMMARY"
echo "cfg=$CFG fusion=$FUSION lambda=$LAM" | tee -a "$SUMMARY"
echo "running" > "$STATUS"

python preprocess/process_image.py --config "$CFG" 2>&1 | tee -a "$LOGDIR/extract_${CFG}.log"

is_done() {
  local logf="$1"
  [ -f "$logf" ] && grep -q "Best metrics" "$logf" && grep -q "AVG top_1_acc:" "$logf"
}

for seed in $SEEDS; do
  ld_tag="$(echo "$LAM" | tr '.' 'p')"
  tag="2.6.a_${CFG}_${FUSION}_ld${ld_tag}_s${seed}"
  logf="$LOGDIR/train_${tag}.log"

  echo "" | tee -a "$SUMMARY"
  if is_done "$logf"; then
    echo "########## SKIP ${tag} (already finished) ##########" | tee -a "$SUMMARY"
    grep -A 25 "All metrics (selected by validation set)" "$logf" | tee -a "$SUMMARY" || true
    continue
  fi

  echo "########## ${tag} $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "CURRENT=${tag}" > "$STATUS"

  python main_eeg.py \
    --freq_config "$CFG" \
    --fusion_mode "$FUSION" \
    --lambda_dyn "$LAM" \
    --seeds "$seed" \
    2>&1 | tee "$logf"

  echo "----- metrics ($tag) -----" | tee -a "$SUMMARY"
  grep -A 25 "All metrics (selected by validation set)" "$logf" | tee -a "$SUMMARY" || true
done

echo "" | tee -a "$SUMMARY"
echo "=== Exp2-2.6.a seeds ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$STATUS"
echo "View: bash scripts/show_exp2_26_seeds_results.sh" | tee -a "$SUMMARY"
