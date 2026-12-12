#!/usr/bin/env bash
# Show Exp7 (y_gauss_lf12) final metrics.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CFG="y_gauss_lf12"

echo "================ runner_exp7 tail ================"
if [ -f logs_freq_exp7/runner.log ]; then
  tail -n 40 logs_freq_exp7/runner.log
else
  echo "(no logs_freq_exp7/runner.log yet)"
fi

echo ""
echo "================ SUMMARY ================"
if [ -f logs_freq_exp7/SUMMARY.txt ]; then
  cat logs_freq_exp7/SUMMARY.txt
else
  echo "(no SUMMARY yet)"
fi

echo ""
echo "================ metrics $CFG ================"
if [ -f "logs_freq_exp7/train_${CFG}.log" ]; then
  grep -A 20 "All metrics (selected by validation set)" "logs_freq_exp7/train_${CFG}.log" || echo "(not finished)"
fi
latest_log="$(ls -t logs/main_eeg.py/${CFG}/*/*.log 2>/dev/null | head -n 1 || true)"
if [ -n "$latest_log" ]; then
  echo "from $latest_log:"
  grep -A 20 "All metrics (selected by validation set)" "$latest_log" || true
else
  echo "(no logs/main_eeg.py/${CFG}/ yet)"
fi
