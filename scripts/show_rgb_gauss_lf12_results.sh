#!/usr/bin/env bash
# Show final All/Best metrics for rgb_gauss_lf12
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CFG="rgb_gauss_lf12"

echo "================ runner status ================"
if [ -f logs_freq_ablation/runner_${CFG}.log ]; then
  tail -n 40 "logs_freq_ablation/runner_${CFG}.log"
elif [ -f logs_freq_ablation/runner.log ]; then
  tail -n 40 logs_freq_ablation/runner.log
else
  echo "(no runner log yet)"
fi

echo ""
echo "================ SUMMARY ================"
if [ -f "logs_freq_ablation/SUMMARY_${CFG}.txt" ]; then
  cat "logs_freq_ablation/SUMMARY_${CFG}.txt"
else
  echo "(no SUMMARY yet)"
fi

echo ""
echo "================ metrics from train tee log ================"
if [ -f "logs_freq_ablation/train_${CFG}.log" ]; then
  grep -A 20 "All metrics (selected by validation set)" "logs_freq_ablation/train_${CFG}.log" || echo "(not finished)"
else
  echo "(no train_${CFG}.log yet)"
fi

echo ""
echo "================ metrics from logs/main_eeg.py ================"
latest_log="$(ls -t logs/main_eeg.py/${CFG}/*/*.log 2>/dev/null | head -n 1 || true)"
if [ -n "$latest_log" ]; then
  echo "log: $latest_log"
  grep -A 20 "All metrics (selected by validation set)" "$latest_log" || echo "(metrics block not found)"
else
  echo "(no logs/main_eeg.py/${CFG}/... yet)"
fi
