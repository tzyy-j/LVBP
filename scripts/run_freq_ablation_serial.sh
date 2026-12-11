#!/usr/bin/env bash
# Serial offline pipeline: extract features -> train for 3 experiments.
# Usage (on server, inside LVBP env or let script activate):
#   cd /workspace/jwy/LVBP12.8
#   nohup bash scripts/run_freq_ablation_serial.sh > logs_freq_ablation/runner.log 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# activate conda if available
if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
mkdir -p "$ROOT/logs_freq_ablation"

CONFIGS=(lf6_hf6_orig lf6_hf3 lf12)
SUMMARY="$ROOT/logs_freq_ablation/SUMMARY.txt"
echo "=== freq ablation start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"

for cfg in "${CONFIGS[@]}"; do
  echo "" | tee -a "$SUMMARY"
  echo "########## CONFIG=$cfg $(date -Is) ##########" | tee -a "$SUMMARY"

  echo "[1/2] extract features: $cfg" | tee -a "$SUMMARY"
  python preprocess/process_image.py --config "$cfg" 2>&1 | tee "$ROOT/logs_freq_ablation/extract_${cfg}.log"

  echo "[2/2] train: $cfg" | tee -a "$SUMMARY"
  python main_eeg.py --freq_config "$cfg" 2>&1 | tee "$ROOT/logs_freq_ablation/train_${cfg}.log"

  # collect final metrics block into summary (also kept in train_*.log via tee)
  echo "----- metrics ($cfg) -----" | tee -a "$SUMMARY"
  grep -A 20 "All metrics (selected by validation set)" "$ROOT/logs_freq_ablation/train_${cfg}.log" | tee -a "$SUMMARY" || true
done

echo "" | tee -a "$SUMMARY"
echo "=== ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "View: bash scripts/show_freq_ablation_results.sh" | tee -a "$SUMMARY"
