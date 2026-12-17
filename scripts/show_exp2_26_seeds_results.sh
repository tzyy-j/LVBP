#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/exp2_26_seeds"
_show_runner "$LOGDIR"

CFG="rgb_disk_lf10_hf6"
echo ""
echo "================ 2.6.a 10LF+6HF D2 λ=1.0 per-seed ================"
echo "seed21 (exp2 历史): Val=0.818  Best=0.856"

for seed in 21 42 2026; do
  # seed21 may live in logs/exp2/; 42/2026 in exp2_26_seeds/
  tag="2.6.a_${CFG}_dyn_ctx_ld1p0_s${seed}"
  f="$LOGDIR/train_${tag}.log"
  if [ ! -f "$f" ] && [ "$seed" = "21" ]; then
    f="$ROOT/logs/exp2/train_${tag}.log"
  fi
  echo ""
  echo "########## seed=${seed} ##########"
  _extract_block "$f"
done

echo ""
echo "================ compact ================"
printf "%-8s %10s %10s\n" "seed" "Val@1" "Best@1"
for seed in 21 42 2026; do
  tag="2.6.a_${CFG}_dyn_ctx_ld1p0_s${seed}"
  f="$LOGDIR/train_${tag}.log"
  if [ ! -f "$f" ] && [ "$seed" = "21" ]; then
    f="$ROOT/logs/exp2/train_${tag}.log"
  fi
  printf "%-8s %10s %10s\n" "$seed" "$(_avg_line "$f" val)" "$(_avg_line "$f" best)"
done

echo ""
echo "Tip: tail -f logs/exp2_26_seeds/runner.log"
