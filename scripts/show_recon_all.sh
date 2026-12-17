#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "################################################################"
echo "# RECON STATUS  $(date -Is)"
echo "################################################################"

echo ""
echo "======== Stage1 retrieval ========"
bash "$ROOT/scripts/show_recon_prep_retrieval.sh" 2>/dev/null | tail -n 40 || true

echo ""
echo "======== Stage2 cache ========"
bash "$ROOT/scripts/show_recon_prep_cache.sh" 2>/dev/null | tail -n 25 || true

echo ""
echo "======== R1 ========"
if [ -f logs/recon_r1/STATUS.txt ]; then echo -n "STATUS: "; cat logs/recon_r1/STATUS.txt; fi
if [ -f logs/recon_r1/runner.pid ]; then
  pid=$(cat logs/recon_r1/runner.pid)
  if kill -0 "$pid" 2>/dev/null; then echo "PID=$pid alive"; else echo "PID=$pid dead"; fi
fi
grep -E "BEST val_mse|Prior training finished" logs/recon_r1/train_r1.log 2>/dev/null | tail -n 5 || echo "(r1 not finished)"

echo ""
echo "======== R2 ========"
if [ -f logs/recon_r2/STATUS.txt ]; then echo -n "STATUS: "; cat logs/recon_r2/STATUS.txt; fi
if [ -f logs/recon_r2/runner.pid ]; then
  pid=$(cat logs/recon_r2/runner.pid)
  if kill -0 "$pid" 2>/dev/null; then echo "PID=$pid alive"; else echo "PID=$pid dead"; fi
fi
grep -E "BEST val_mse|Prior training finished|gamma=" logs/recon_r2/train_r2.log 2>/dev/null | tail -n 5 || echo "(r2 not finished)"

echo ""
echo "======== SDXL (default R2) ========"
MODE="${MODE:-r2}"
if [ -f "logs/recon_sdxl_${MODE}/STATUS.txt" ]; then
  echo -n "STATUS: "; cat "logs/recon_sdxl_${MODE}/STATUS.txt"
fi
if [ -f "logs/recon_sdxl_${MODE}/runner.pid" ]; then
  pid=$(cat "logs/recon_sdxl_${MODE}/runner.pid")
  if kill -0 "$pid" 2>/dev/null; then echo "PID=$pid alive"; else echo "PID=$pid dead"; fi
fi
latest_csv="$(ls -t logs/recon_sdxl_${MODE}/*/metrics.csv 2>/dev/null | head -n 1 || true)"
if [ -n "$latest_csv" ]; then
  echo "metrics: $latest_csv"
  cat "$latest_csv"
else
  echo "(sdxl metrics not finished — bash scripts/show_recon_sdxl.sh)"
fi

echo ""
echo "Live:"
echo "  tail -f logs/recon_prep/runner_retrieval.log"
echo "  tail -f logs/recon_prep/runner_cache.log"
echo "  tail -f logs/recon_r1/runner.log"
echo "  tail -f logs/recon_r2/runner.log"
echo "  tail -f logs/recon_sdxl_${MODE}/runner.log"
