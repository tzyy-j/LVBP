#!/usr/bin/env bash
# D2 main method only (serial): ⑧c + ⑨c dyn_ctx. No feature re-extract.
# Runner/tee logs: logs/d2/
# Per-run logs:    logs/main_eeg.py/<cfg>_dyn_ctx/<timestamp>/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOGDIR="$ROOT/logs/d2"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"

# ⑧c = rgb_gauss_lf12 + dyn_ctx ; ⑨c = rgb_disk_lf6_hf6 + dyn_ctx
RUNS="rgb_gauss_lf12 rgb_disk_lf6_hf6"
FUSION="dyn_ctx"
LAMBDA_DYN="${LAMBDA_DYN:-1.0}"
SUMMARY="$LOGDIR/SUMMARY.txt"

echo "=== D2 dyn_ctx serial start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES lambda_dyn=$LAMBDA_DYN ===" | tee "$SUMMARY"
echo "Skip Static / Dyn-indep; reuse ⑤/⑥ as static baselines. No RN50 re-extract." | tee -a "$SUMMARY"

for cfg in $RUNS; do
  tag="${cfg}_${FUSION}"
  echo "" | tee -a "$SUMMARY"
  echo "########## ${tag} $(date -Is) ##########" | tee -a "$SUMMARY"

  echo "[train] --freq_config $cfg --fusion_mode $FUSION --lambda_dyn $LAMBDA_DYN" | tee -a "$SUMMARY"
  python main_eeg.py \
    --freq_config "$cfg" \
    --fusion_mode "$FUSION" \
    --lambda_dyn "$LAMBDA_DYN" \
    2>&1 | tee "$LOGDIR/train_${tag}.log"

  echo "----- metrics ($tag) -----" | tee -a "$SUMMARY"
  # All metrics + Best metrics block
  grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag}.log" | tee -a "$SUMMARY" || true

  latest_log="$(ls -t "$ROOT/logs/main_eeg.py/${tag}"/*/*.log 2>/dev/null | head -n 1 || true)"
  echo "main_eeg_log=$latest_log" | tee -a "$SUMMARY"
done

echo "" | tee -a "$SUMMARY"
echo "=== ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "View: bash scripts/show_d2_results.sh" | tee -a "$SUMMARY"
