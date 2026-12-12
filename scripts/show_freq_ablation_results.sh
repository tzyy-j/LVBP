#!/usr/bin/env bash
set -eu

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
  if [ -f "logs_freq_ablation/train_${cfg}.log" ]; then
    grep -A 20 "All metrics (selected by validation set)" "logs_freq_ablation/train_${cfg}.log" || echo "(metrics not finished)"
  else
    echo "(no train log yet)"
  fi
done
