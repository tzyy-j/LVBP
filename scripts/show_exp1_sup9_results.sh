#!/usr/bin/env bash
# 查看 ⑨ D2 λ=1.0 补跑结果（可边跑边看）
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/exp1_sup9"
_show_runner "$LOGDIR"

CFG="rgb_disk_lf6_hf6"
echo ""
echo "================ ⑨ D2 λ=1.0 (1.4) per-seed ================"
echo "对照：seed21 历史 ⑨ Best AVG top_1 ≈ 0.849 / Val ≈ 0.814"

for seed in 21 42 2026; do
  tag="1.4_${CFG}_dyn_ctx_ld1p0_s${seed}"
  f="$LOGDIR/train_${tag}.log"
  echo ""
  echo "########## seed=${seed} ##########"
  _extract_block "$f"
done

echo ""
echo "================ compact ================"
printf "%-8s %10s %10s\n" "seed" "Val@1" "Best@1"
for seed in 21 42 2026; do
  f="$LOGDIR/train_1.4_${CFG}_dyn_ctx_ld1p0_s${seed}.log"
  v="$(_avg_line "$f" val)"
  b="$(_avg_line "$f" best)"
  printf "%-8s %10s %10s\n" "$seed" "$v" "$b"
done

echo ""
echo "Tip: tail -f logs/exp1_sup9/runner.log"
