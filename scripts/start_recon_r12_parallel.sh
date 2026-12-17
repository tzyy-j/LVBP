#!/usr/bin/env bash
# Launch R1 and R2 in parallel (require features already cached).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs/recon_r1 logs/recon_r2
sed -i 's/\r$//' scripts/run_recon_r1.sh scripts/run_recon_r2.sh 2>/dev/null || true
chmod +x scripts/run_recon_r1.sh scripts/run_recon_r2.sh 2>/dev/null || true

if [ ! -f logs/recon_cache/features/eeg_train.pt ] || [ ! -f logs/recon_cache/features/image_clip_vit_h.pt ]; then
  echo "ERROR: missing logs/recon_cache/features/*.pt — run Stage1+2 first"
  exit 1
fi

R1_GPU="${RECON_R1_GPU:-1}"
R2_GPU="${RECON_R2_GPU:-2}"

CUDA_VISIBLE_DEVICES="$R1_GPU" nohup bash scripts/run_recon_r1.sh > logs/recon_r1/runner.log 2>&1 &
echo $! > logs/recon_r1/runner.pid
echo "R1 PID=$(cat logs/recon_r1/runner.pid) GPU=$R1_GPU"

CUDA_VISIBLE_DEVICES="$R2_GPU" nohup bash scripts/run_recon_r2.sh > logs/recon_r2/runner.log 2>&1 &
echo $! > logs/recon_r2/runner.pid
echo "R2 PID=$(cat logs/recon_r2/runner.pid) GPU=$R2_GPU"

echo "bash scripts/show_recon_all.sh"
echo "tail -f logs/recon_r1/runner.log"
echo "tail -f logs/recon_r2/runner.log"
