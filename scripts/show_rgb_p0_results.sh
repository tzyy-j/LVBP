#!/usr/bin/env bash
# Show final All/Best metrics for RGB P0 serial runs.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "================ runner tail ================"
if [ -f logs_freq_p0/runner.log ]; then
  tail -n 40 logs_freq_p0/runner.log
else
  echo "(no logs_freq_p0/runner.log yet)"
fi

echo ""
echo "================ SUMMARY.txt ================"
if [ -f logs_freq_p0/SUMMARY.txt ]; then
  cat logs_freq_p0/SUMMARY.txt
else
  echo "(no SUMMARY yet)"
fi

echo ""
echo "================ per-config metrics ================"
for cfg in rgb_gauss_lf12 rgb_disk_lf6_hf6; do
  echo ""
  echo "########## $cfg ##########"
  if [ -f "logs_freq_p0/train_${cfg}.log" ]; then
    echo "from logs_freq_p0/train_${cfg}.log:"
    grep -A 20 "All metrics (selected by validation set)" "logs_freq_p0/train_${cfg}.log" || echo "(not finished)"
  fi
  latest_log="$(ls -t logs/main_eeg.py/${cfg}/*/*.log 2>/dev/null | head -n 1 || true)"
  if [ -n "$latest_log" ]; then
    echo "from $latest_log:"
    grep -A 20 "All metrics (selected by validation set)" "$latest_log" || true
  else
    echo "(no logs/main_eeg.py/${cfg}/ yet)"
  fi
done
