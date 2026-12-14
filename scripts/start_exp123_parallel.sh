#!/usr/bin/env bash
# Launch Exp1 / Exp2 / Exp3 in parallel (serial jobs inside each).
# Default GPUs: Exp1->0  Exp2->1  Exp3->2  (override via EXP1_GPU etc.)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

chmod +x \
  scripts/run_exp1_serial.sh scripts/run_exp2_serial.sh scripts/run_exp3_serial.sh \
  scripts/show_exp1_results.sh scripts/show_exp2_results.sh scripts/show_exp3_results.sh \
  scripts/show_all_exps.sh scripts/_show_exp_common.sh \
  scripts/start_exp123_parallel.sh 2>/dev/null || true

mkdir -p logs/exp1 logs/exp2 logs/exp3

EXP1_GPU="${EXP1_GPU:-0}"
EXP2_GPU="${EXP2_GPU:-1}"
EXP3_GPU="${EXP3_GPU:-2}"

echo "Launching Exp1 on GPU $EXP1_GPU ..."
CUDA_VISIBLE_DEVICES="$EXP1_GPU" nohup bash scripts/run_exp1_serial.sh \
  > logs/exp1/runner.log 2>&1 &
echo $! > logs/exp1/runner.pid
echo "  Exp1 PID=$(cat logs/exp1/runner.pid)"

echo "Launching Exp2 on GPU $EXP2_GPU ..."
CUDA_VISIBLE_DEVICES="$EXP2_GPU" nohup bash scripts/run_exp2_serial.sh \
  > logs/exp2/runner.log 2>&1 &
echo $! > logs/exp2/runner.pid
echo "  Exp2 PID=$(cat logs/exp2/runner.pid)"

echo "Launching Exp3 on GPU $EXP3_GPU ..."
CUDA_VISIBLE_DEVICES="$EXP3_GPU" nohup bash scripts/run_exp3_serial.sh \
  > logs/exp3/runner.log 2>&1 &
echo $! > logs/exp3/runner.pid
echo "  Exp3 PID=$(cat logs/exp3/runner.pid)"

echo ""
echo "Monitor:"
echo "  bash scripts/show_all_exps.sh"
echo "  bash scripts/show_exp2_results.sh   # even mid-run"
echo "  tail -f logs/exp1/runner.log"
echo "  tail -f logs/exp2/runner.log"
echo "  tail -f logs/exp3/runner.log"
