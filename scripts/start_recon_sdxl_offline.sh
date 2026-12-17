#!/usr/bin/env bash
# Offline nohup launcher for SDXL stage (default R2).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MODE="${MODE:-r2}"
mkdir -p "logs/recon_sdxl_${MODE}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
nohup bash scripts/run_recon_sdxl.sh \
  > "logs/recon_sdxl_${MODE}/runner.log" 2>&1 &
echo $! > "logs/recon_sdxl_${MODE}/runner.pid"
echo "SDXL mode=$MODE PID=$(cat logs/recon_sdxl_${MODE}/runner.pid) GPU=$CUDA_VISIBLE_DEVICES"
echo "tail -f logs/recon_sdxl_${MODE}/runner.log"
echo "MODE=$MODE bash scripts/show_recon_sdxl.sh"
