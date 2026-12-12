#!/usr/bin/env bash
# Serial: extract RGB-Gaussian-LF12 features -> train main_eeg.py
# Logs also under logs/main_eeg.py/rgb_gauss_lf12/<timestamp>/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
CFG="rgb_gauss_lf12"
mkdir -p "$ROOT/logs_freq_ablation"

SUMMARY="$ROOT/logs_freq_ablation/SUMMARY_${CFG}.txt"
echo "=== ${CFG} start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"

echo "[1/2] extract features: $CFG" | tee -a "$SUMMARY"
python preprocess/process_image.py --config "$CFG" --force 2>&1 | tee "$ROOT/logs_freq_ablation/extract_${CFG}.log"

echo "[2/2] train: $CFG  (logs -> logs/main_eeg.py/${CFG}/...)" | tee -a "$SUMMARY"
python main_eeg.py --freq_config "$CFG" 2>&1 | tee "$ROOT/logs_freq_ablation/train_${CFG}.log"

echo "----- metrics ($CFG) -----" | tee -a "$SUMMARY"
grep -A 20 "All metrics (selected by validation set)" "$ROOT/logs_freq_ablation/train_${CFG}.log" | tee -a "$SUMMARY" || true

echo "=== ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "View: bash scripts/show_rgb_gauss_lf12_results.sh" | tee -a "$SUMMARY"
