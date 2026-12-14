#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/exp2_sup"
_show_runner "$LOGDIR"

SEED="${EXP2_SUP_SEED:-21}"
LAM="${EXP2_SUP_LAMBDA:-1.0}"
ld_tag="$(echo "$LAM" | tr '.' 'p')"

JOBS=(
  "2.12:rgb_disk_lf12_hf6"
  "2.13:rgb_disk_lf12_hf8"
  "2.14:rgb_disk_lf6_mf6_hf6"
)

echo ""
echo "================ Exp2-sup (D2 λ=${LAM} seed=${SEED}) ================"
echo "对照 ⑨ Best≈0.849 | 2.4 Best=0.854 | 2.6 Best=0.856"

for job in "${JOBS[@]}"; do
  id="${job%%:*}"
  cfg="${job##*:}"
  tag="${id}_${cfg}_dyn_ctx_ld${ld_tag}_s${SEED}"
  echo ""
  echo "########## ${id} ${cfg} ##########"
  _extract_block "$LOGDIR/train_${tag}.log"
done

echo ""
echo "================ compact ================"
printf "%-6s %-32s %10s %10s\n" "id" "config" "Val@1" "Best@1"
for job in "${JOBS[@]}"; do
  id="${job%%:*}"
  cfg="${job##*:}"
  f="$LOGDIR/train_${id}_${cfg}_dyn_ctx_ld${ld_tag}_s${SEED}.log"
  printf "%-6s %-32s %10s %10s\n" "$id" "$cfg" "$(_avg_line "$f" val)" "$(_avg_line "$f" best)"
done

echo ""
echo "Tip: tail -f logs/exp2_sup/runner.log"
