#!/usr/bin/env bash
# Show ⑩⑪⑫ lambda ablation (All + Best). Safe after disconnect.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOGDIR="$ROOT/logs/d2_lambda"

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
  echo "(no logs/d2_lambda/runner.log yet)"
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
for tag in \
  rgb_disk_lf6_hf6_dyn_ctx_ld0p1 \
  rgb_disk_lf6_hf6_dyn_ctx_ld0p25 \
  rgb_disk_lf6_hf6_dyn_ctx_ld0p5
do
  echo ""
  echo "########## $tag ##########"
  if [ -f "$LOGDIR/train_${tag}.log" ]; then
    echo "--- from logs/d2_lambda/train_${tag}.log ---"
    grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag}.log" \
      || echo "(metrics not finished in tee log)"
  else
    echo "(no logs/d2_lambda/train_${tag}.log yet)"
  fi
  latest_log="$(ls -t "$ROOT/logs/main_eeg.py/${tag}"/*/*.log 2>/dev/null | head -n 1 || true)"
  if [ -n "${latest_log}" ]; then
    echo "--- from $latest_log ---"
    grep -A 25 "All metrics (selected by validation set)" "$latest_log" || true
  else
    echo "(no logs/main_eeg.py/${tag}/ yet)"
  fi
done
