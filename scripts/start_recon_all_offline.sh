#!/usr/bin/env bash
# One-shot offline: Stage1 retrieval -> Stage2 cache -> R1||R2 parallel.
# Start once tonight; check results tomorrow morning.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

sed -i 's/\r$//' scripts/run_recon_*.sh scripts/show_recon_*.sh scripts/start_recon_*.sh scripts/_show_exp_common.sh 2>/dev/null || true
chmod +x scripts/run_recon_*.sh scripts/show_recon_*.sh scripts/start_recon_*.sh 2>/dev/null || true

PREP_GPU="${RECON_PREP_GPU:-0}"
R1_GPU="${RECON_R1_GPU:-1}"
R2_GPU="${RECON_R2_GPU:-2}"

mkdir -p logs/recon_prep logs/recon_cache logs/recon_r1 logs/recon_r2

echo "=== recon ALL start $(date -Is) prep_gpu=$PREP_GPU r1=$R1_GPU r2=$R2_GPU ==="

echo "==== Stage1 retrieval ===="
CUDA_VISIBLE_DEVICES="$PREP_GPU" bash scripts/run_recon_retrieval_serial.sh

echo "==== Stage2 cache ===="
CUDA_VISIBLE_DEVICES="$PREP_GPU" bash scripts/run_recon_cache_serial.sh

if [ ! -f logs/recon_cache/features/eeg_train.pt ] || [ ! -f logs/recon_cache/features/image_clip_vit_h.pt ]; then
  echo "ERROR: cache missing after Stage2"
  exit 1
fi

echo "==== Launch R1||R2 ===="
CUDA_VISIBLE_DEVICES="$R1_GPU" nohup bash scripts/run_recon_r1.sh > logs/recon_r1/runner.log 2>&1 &
echo $! > logs/recon_r1/runner.pid
echo "R1 PID=$(cat logs/recon_r1/runner.pid) GPU=$R1_GPU"

CUDA_VISIBLE_DEVICES="$R2_GPU" nohup bash scripts/run_recon_r2.sh > logs/recon_r2/runner.log 2>&1 &
echo $! > logs/recon_r2/runner.pid
echo "R2 PID=$(cat logs/recon_r2/runner.pid) GPU=$R2_GPU"

# wait until both R1 and R2 finish so outer nohup keeps the job alive / status clear
r1_pid="$(cat logs/recon_r1/runner.pid)"
r2_pid="$(cat logs/recon_r2/runner.pid)"
echo "waiting for R1=$r1_pid R2=$r2_pid ..."
wait "$r1_pid" || true
wait "$r2_pid" || true

echo "=== recon ALL DONE $(date -Is) ==="
echo "View: bash scripts/show_recon_all.sh"
