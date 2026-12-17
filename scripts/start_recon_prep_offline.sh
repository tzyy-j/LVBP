#!/usr/bin/env bash
# Offline: Stage1 retrieval then Stage2 cache (serial), nohup-friendly.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
sed -i 's/\r$//' scripts/run_recon_*.sh scripts/show_recon_*.sh scripts/_show_exp_common.sh 2>/dev/null || true
chmod +x scripts/run_recon_*.sh scripts/show_recon_*.sh scripts/start_recon_*.sh 2>/dev/null || true
mkdir -p logs/recon_prep

PREP_GPU="${RECON_PREP_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export CUDA_VISIBLE_DEVICES="$PREP_GPU"

{
  echo "==== Stage1 retrieval $(date -Is) ===="
  bash scripts/run_recon_retrieval_serial.sh
  echo "==== Stage2 cache $(date -Is) ===="
  bash scripts/run_recon_cache_serial.sh
  echo "==== PREP ALL DONE $(date -Is) ===="
  echo "Next: launch R1||R2 with start_recon_r12_parallel.sh"
} > logs/recon_prep/runner.log 2>&1
