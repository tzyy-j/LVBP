#!/usr/bin/env bash
# Print final All/Best metrics for the three frequency ablation runs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "================ runner status ================"
if [ -f logs_freq_ablation/runner.log ]; then
  tail -n 30 logs_freq_ablation/runner.log
else
  echo "(no logs_freq_ablation/runner.log yet)"
fi

echo ""
echo "================ SUMMARY.txt ================"
if [ -f logs_freq_ablation/SUMMARY.txt ]; then
  cat logs_freq_ablation/SUMMARY.txt
else
  echo "(no SUMMARY yet)"
fi

echo ""
echo "================ per-config final metrics ================"
for cfg in lf6_hf6_orig lf6_hf3 lf12; do
  echo ""
  echo "########## $cfg ##########"
  latest_log="$(ls -t logs/main_eeg.py/${cfg}/*/*.log 2>/dev/null | head -n 1 || true)"
  if [ -z "$latest_log" ]; then
    # fallback: any log mentioning this config under Brain_Visual_Encoder_EEG
    latest_log="$(ls -t logs/main_eeg.py/*/*/*.log 2>/dev/null | head -n 1 || true)"
    echo "(no dedicated folder logs/main_eeg.py/${cfg}/ yet)"
    # try train log
    if [ -f "logs_freq_ablation/train_${cfg}.log" ]; then
      echo "from logs_freq_ablation/train_${cfg}.log:"
      grep -A 20 "All metrics (selected by validation set)" "logs_freq_ablation/train_${cfg}.log" || echo "(metrics not finished)"
    fi
    continue
  fi
  echo "log: $latest_log"
  grep -A 20 "All metrics (selected by validation set)" "$latest_log" || echo "(metrics block not found)"
  # also show from tee'd train log if present
  if [ -f "logs_freq_ablation/train_${cfg}.log" ]; then
    echo "(tee log) logs_freq_ablation/train_${cfg}.log"
    grep -A 20 "All metrics (selected by validation set)" "logs_freq_ablation/train_${cfg}.log" || true
  fi
done
