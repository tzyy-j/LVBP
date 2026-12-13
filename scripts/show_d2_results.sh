#!/usr/bin/env bash
# Show D2 ⑧c / ⑨c final All + Best metrics (safe after disconnect).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOGDIR="$ROOT/logs/d2"

echo "================ runner status ================"
if [ -f "$LOGDIR/runner.pid" ]; then
  pid="$(cat "$LOGDIR/runner.pid")"
  if kill -0 "$pid" 2>/dev/null; then
    echo "RUNNING pid=$pid"
  else
    echo "NOT RUNNING (last pid=$pid)"
  fi
else
  echo "(no runner.pid)"
fi

echo ""
echo "================ runner.log (tail) ================"
if [ -f "$LOGDIR/runner.log" ]; then
  tail -n 40 "$LOGDIR/runner.log"
else
  echo "(no logs/d2/runner.log yet)"
fi

echo ""
echo "================ SUMMARY.txt ================"
if [ -f "$LOGDIR/SUMMARY.txt" ]; then
  cat "$LOGDIR/SUMMARY.txt"
else
  echo "(no SUMMARY yet)"
fi

echo ""
echo "================ per-exp final metrics (All + Best) ================"
for tag in rgb_gauss_lf12_dyn_ctx rgb_disk_lf6_hf6_dyn_ctx; do
  echo ""
  echo "########## $tag ##########"
  if [ -f "$LOGDIR/train_${tag}.log" ]; then
    echo "--- from logs/d2/train_${tag}.log ---"
    grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag}.log" \
      || echo "(metrics not finished in tee log)"
  else
    echo "(no logs/d2/train_${tag}.log yet)"
  fi
  latest_log="$(ls -t "$ROOT/logs/main_eeg.py/${tag}"/*/*.log 2>/dev/null | head -n 1 || true)"
  if [ -n "${latest_log}" ]; then
    echo "--- from $latest_log ---"
    grep -A 25 "All metrics (selected by validation set)" "$latest_log" || true
  else
    echo "(no logs/main_eeg.py/${tag}/ yet)"
  fi
done
