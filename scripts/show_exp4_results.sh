#!/usr/bin/env bash
# Show Exp4 completed / in-progress metrics. Safe while runner is live.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/exp4"
_show_runner "$LOGDIR"

SEED="${EXP4_SEED:-21}"
CFG="rgb_disk_lf6_hf6"
LAM="1.0"
ld_tag="$(echo "$LAM" | tr '.' 'p')"
POOL_K="${EXP4_POOL_LEN:-10}"

echo ""
echo "================ Exp4 EEG temporal (image=⑨) ================"
echo "4.0 baseline ⑨ (not re-run): Val≈0.814  Best≈0.849"
echo "4.2 skipped by default (≈4.1); logs appear only if EXP4_INCLUDE_42=1"

print_one() {
  local id="$1" mode="$2" label="$3"
  local tag
  if [ "$mode" = "pool50" ]; then
    tag="${id}_${CFG}_dyn_ctx_ld${ld_tag}_eeg_${mode}_s${SEED}"
  else
    tag="${id}_${CFG}_dyn_ctx_ld${ld_tag}_eeg_${mode}_k${POOL_K}_s${SEED}"
  fi
  echo ""
  echo "########## ${id} ${label} ##########"
  _extract_block "$LOGDIR/train_${tag}.log"
}

print_one "4.1" "pool50" "no-window AdaptiveAvgPool→50"
print_one "4.2" "win5_nonoverlap" "5 equal non-overlap →10"
print_one "4.3" "win6_equal_overlap" "6 equal overlap →10"
print_one "4.4" "win6_unequal_overlap" "6 unequal overlap →10"

echo ""
echo "================ compact Val / Best Top-1 ================"
printf "%-6s %-28s %10s %10s\n" "id" "mode" "Val@1" "Best@1"
printf "%-6s %-28s %10s %10s\n" "4.0" "global_mlp (⑨ hist)" "0.814" "0.849"
for spec in "4.1:pool50" "4.2:win5_nonoverlap" "4.3:win6_equal_overlap" "4.4:win6_unequal_overlap"; do
  id="${spec%%:*}"
  mode="${spec##*:}"
  if [ "$mode" = "pool50" ]; then
    f="$LOGDIR/train_${id}_${CFG}_dyn_ctx_ld${ld_tag}_eeg_${mode}_s${SEED}.log"
  else
    f="$LOGDIR/train_${id}_${CFG}_dyn_ctx_ld${ld_tag}_eeg_${mode}_k${POOL_K}_s${SEED}.log"
  fi
  printf "%-6s %-28s %10s %10s\n" "$id" "$mode" "$(_avg_line "$f" val)" "$(_avg_line "$f" best)"
done

echo ""
echo "Tip: tail -f logs/exp4/runner.log"
