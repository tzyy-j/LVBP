#!/usr/bin/env bash
# Serial offline: P0 RGB+Gauss LF12, then RGB+disk 6LF+6HF.
# Logs: logs/main_eeg.py/<config>/<timestamp>/  + logs_freq_p0/
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
mkdir -p "$ROOT/logs_freq_p0" "$ROOT/logs/main_eeg.py"

CONFIGS="rgb_gauss_lf12 rgb_disk_lf6_hf6"
SUMMARY="$ROOT/logs_freq_p0/SUMMARY.txt"
echo "=== RGB P0 serial start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"

for cfg in $CONFIGS; do
  echo "" | tee -a "$SUMMARY"
  echo "########## CONFIG=$cfg $(date -Is) ##########" | tee -a "$SUMMARY"

  echo "[1/2] extract: $cfg" | tee -a "$SUMMARY"
  python preprocess/process_image.py --config "$cfg" --force 2>&1 | tee "$ROOT/logs_freq_p0/extract_${cfg}.log"

  echo "[2/2] train: $cfg  (logs -> logs/main_eeg.py/${cfg}/...)" | tee -a "$SUMMARY"
  python main_eeg.py --freq_config "$cfg" 2>&1 | tee "$ROOT/logs_freq_p0/train_${cfg}.log"

  echo "----- metrics ($cfg) -----" | tee -a "$SUMMARY"
  grep -A 20 "All metrics (selected by validation set)" "$ROOT/logs_freq_p0/train_${cfg}.log" | tee -a "$SUMMARY" || true

  latest_log="$(ls -t "$ROOT/logs/main_eeg.py/${cfg}"/*/*.log 2>/dev/null | head -n 1 || true)"
  echo "main_eeg_log=$latest_log" | tee -a "$SUMMARY"
done

echo "" | tee -a "$SUMMARY"
echo "=== ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "View: bash scripts/show_rgb_p0_results.sh" | tee -a "$SUMMARY"
