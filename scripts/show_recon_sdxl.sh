#!/usr/bin/env bash
# View SDXL generation + MindEye metrics status.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MODE="${MODE:-r2}"
LOGDIR="$ROOT/logs/recon_sdxl_${MODE}"

echo "================ recon SDXL mode=$MODE ================"
if [ -f "$LOGDIR/STATUS.txt" ]; then
  echo -n "STATUS: "; cat "$LOGDIR/STATUS.txt"
fi
if [ -f "$LOGDIR/runner.pid" ]; then
  pid="$(cat "$LOGDIR/runner.pid")"
  if kill -0 "$pid" 2>/dev/null; then
    echo "PID=$pid alive"
  else
    echo "PID=$pid dead"
  fi
fi

echo ""
echo ""
echo "----- PROGRESS (latest run) -----"
latest_prog="$(ls -t "$LOGDIR"/*/PROGRESS.txt 2>/dev/null | head -n 1 || true)"
if [ -n "$latest_prog" ]; then
  echo "from $latest_prog"
  cat "$latest_prog"
else
  echo "(no PROGRESS.txt yet)"
fi

echo ""
echo "----- SUMMARY -----"
if [ -f "$LOGDIR/SUMMARY.txt" ]; then
  cat "$LOGDIR/SUMMARY.txt"
else
  echo "(no SUMMARY yet)"
fi

echo ""
echo "----- latest metrics.csv -----"
latest_csv="$(ls -t "$LOGDIR"/*/metrics.csv 2>/dev/null | head -n 1 || true)"
if [ -n "$latest_csv" ]; then
  echo "from $latest_csv"
  cat "$latest_csv"
else
  echo "(no metrics.csv yet)"
fi

echo ""
echo "----- generate log tail -----"
if [ -f "$LOGDIR/runner.log" ]; then
  tail -n 40 "$LOGDIR/runner.log"
elif [ -f "$LOGDIR/generate_${MODE}.log" ]; then
  tail -n 40 "$LOGDIR/generate_${MODE}.log"
else
  echo "(no generate log yet)"
fi

echo ""
echo "Live:  tail -f logs/recon_sdxl_${MODE}/runner.log"
echo "Show:  MODE=$MODE bash scripts/show_recon_sdxl.sh"
