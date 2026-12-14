#!/usr/bin/env bash
# 并行启动 Exp2-sup + Exp3-sup（各自内部串行）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

chmod +x scripts/run_exp2_sup_serial.sh scripts/show_exp2_sup_results.sh \
  scripts/run_exp3_sup_serial.sh scripts/show_exp3_sup_results.sh \
  scripts/start_exp23_sup_parallel.sh 2>/dev/null || true

# 清 CRLF（Windows 上传常见问题）
sed -i 's/\r$//' scripts/_show_exp_common.sh \
  scripts/run_exp2_sup_serial.sh scripts/show_exp2_sup_results.sh \
  scripts/run_exp3_sup_serial.sh scripts/show_exp3_sup_results.sh \
  scripts/start_exp23_sup_parallel.sh 2>/dev/null || true

mkdir -p logs/exp2_sup logs/exp3_sup

EXP2_GPU="${EXP2_GPU:-1}"
EXP3_GPU="${EXP3_GPU:-2}"

echo "Launching Exp2-sup on GPU $EXP2_GPU ..."
CUDA_VISIBLE_DEVICES="$EXP2_GPU" nohup bash scripts/run_exp2_sup_serial.sh \
  > logs/exp2_sup/runner.log 2>&1 &
echo $! > logs/exp2_sup/runner.pid
echo "  Exp2-sup PID=$(cat logs/exp2_sup/runner.pid)"

echo "Launching Exp3-sup on GPU $EXP3_GPU ..."
CUDA_VISIBLE_DEVICES="$EXP3_GPU" nohup bash scripts/run_exp3_sup_serial.sh \
  > logs/exp3_sup/runner.log 2>&1 &
echo $! > logs/exp3_sup/runner.pid
echo "  Exp3-sup PID=$(cat logs/exp3_sup/runner.pid)"

echo ""
echo "Monitor:"
echo "  bash scripts/show_exp2_sup_results.sh"
echo "  bash scripts/show_exp3_sup_results.sh"
echo "  tail -f logs/exp2_sup/runner.log"
echo "  tail -f logs/exp3_sup/runner.log"
