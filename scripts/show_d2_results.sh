#!/usr/bin/env bash
# Show D2 dyn_ctx (⑧c / ⑨c) metrics from logs_d2/ and latest main_eeg logs.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== logs_d2/SUMMARY.txt ==="
if [ -f "$ROOT/logs_d2/SUMMARY.txt" ]; then
  cat "$ROOT/logs_d2/SUMMARY.txt"
else
  echo "(no SUMMARY yet)"
fi

echo ""
echo "=== latest train logs (tail metrics) ==="
for tag in rgb_gauss_lf12_dyn_ctx rgb_disk_lf6_hf6_dyn_ctx; do
  log="$ROOT/logs_d2/train_${tag}.log"
  echo "----- $tag -----"
  if [ -f "$log" ]; then
    grep -A 20 "All metrics (selected by validation set)" "$log" || tail -n 40 "$log"
  else
    echo "(missing $log)"
  fi
done
