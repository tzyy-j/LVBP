#!/usr/bin/env bash
# Full pipeline: Stage1 retrieval -> Stage2 cache (serial once), then R1||R2 parallel.
# Or only launch R1/R2 if RECON_SKIP_PREP=1 (features already ready).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

sed -i 's/\r$//' scripts/run_recon_*.sh scripts/show_recon_*.sh scripts/_show_exp_common.sh 2>/dev/null || true
chmod +x scripts/run_recon_*.sh scripts/show_recon_*.sh 2>/dev/null || true

PREP_GPU="${RECON_PREP_GPU:-0}"
R1_GPU="${RECON_R1_GPU:-1}"
R2_GPU="${RECON_R2_GPU:-2}"

if [ "${RECON_SKIP_PREP:-0}" != "1" ]; then
  echo "==== Stage1+2 on GPU $PREP_GPU ===="
  mkdir -p logs/recon_prep
  CUDA_VISIBLE_DEVICES="$PREP_GPU" bash scripts/run_recon_retrieval_serial.sh \
    > logs/recon_prep/runner_retrieval.log 2>&1
  CUDA_VISIBLE_DEVICES="$PREP_GPU" bash scripts/run_recon_cache_serial.sh \
    > logs/recon_prep/runner_cache.log 2>&1
fi

echo "==== Launch R1 on GPU $R1_GPU | R2 on GPU $R2_GPU ===="
mkdir -p logs/recon_r1 logs/recon_r2

CUDA_VISIBLE_DEVICES="$R1_GPU" nohup bash scripts/run_recon_r1.sh \
  > logs/recon_r1/runner.log 2>&1 &
echo $! > logs/recon_r1/runner.pid
echo "R1 PID=$(cat logs/recon_r1/runner.pid)"

CUDA_VISIBLE_DEVICES="$R2_GPU" nohup bash scripts/run_recon_r2.sh \
  > logs/recon_r2/runner.log 2>&1 &
echo $! > logs/recon_r2/runner.pid
echo "R2 PID=$(cat logs/recon_r2/runner.pid)"

echo ""
echo "Monitor:"
echo "  bash scripts/show_recon_all.sh"
echo "  tail -f logs/recon_prep/runner_retrieval.log"
echo "  tail -f logs/recon_r1/runner.log"
echo "  tail -f logs/recon_r2/runner.log"
