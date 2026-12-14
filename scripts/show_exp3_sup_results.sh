#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/exp3_sup"
_show_runner "$LOGDIR"

SEED="${EXP3_SUP_SEED:-21}"
CFG="rgb_disk_lf6_hf6"

echo ""
echo "================ Exp3-sup (底座⑨ D2 λ=1.0) ================"
echo "对照 ⑨ Val≈0.814 Best≈0.849 | 先前 3.2 concat Static Best=0.841"

for tag in \
  "3.5_${CFG}_dyn_ctx_ld1p0_lfuse_asym_s${SEED}" \
  "3.6_${CFG}_dyn_ctx_ld1p0_lfuse_asym_w_s${SEED}"
do
  echo ""
  echo "########## ${tag} ##########"
  _extract_block "$LOGDIR/train_${tag}.log"
done

echo ""
echo "================ compact ================"
printf "%-6s %-55s %10s %10s\n" "id" "log" "Val@1" "Best@1"
shopt -s nullglob
for f in "$LOGDIR"/train_3.*.log; do
  base="$(basename "$f")"
  id="${base%%_*}"
  printf "%-6s %-55s %10s %10s\n" "$id" "$base" "$(_avg_line "$f" val)" "$(_avg_line "$f" best)"
done
shopt -u nullglob

echo ""
echo "Tip: tail -f logs/exp3_sup/runner.log"
