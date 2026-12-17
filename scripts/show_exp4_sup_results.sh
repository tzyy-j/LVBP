#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/exp4_sup"
_show_runner "$LOGDIR"

SEED="${EXP4_SUP_SEED:-21}"
CFG="rgb_disk_lf6_hf6"
ld_tag="1p0"

echo ""
echo "================ Exp4-sup (image=⑨) ================"
echo "对照 4.0 ⑨ Val≈0.814 Best≈0.849 | 4.4 avg-pool Val=0.741 Best=0.786"

print_one() {
  local id="$1" mode="$2" k="$3" label="$4"
  local tag
  if [ "$mode" = "mlp_to50" ]; then
    tag="${id}_${CFG}_dyn_ctx_ld${ld_tag}_eeg_${mode}_s${SEED}"
  else
    tag="${id}_${CFG}_dyn_ctx_ld${ld_tag}_eeg_${mode}_k${k}_s${SEED}"
  fi
  echo ""
  echo "########## ${id} ${label} ##########"
  _extract_block "$LOGDIR/train_${tag}.log"
}

print_one "4.5" "mlp_to50" "10" "no-window MLP 250→200→50"
print_one "4.6" "win6_uneq_mlp" "10" "4.4 windows + win MLP →10"
print_one "4.7" "win6_uneq_conv" "10" "4.4 + temporal conv →10"
print_one "4.8" "win6_uneq_conv_res" "10" "4.4 + conv+residual pool →10"
print_one "4.9" "win6_uneq_conv" "20" "4.7 but k=20"

echo ""
echo "================ compact ================"
printf "%-6s %-22s %6s %10s %10s\n" "id" "mode" "k" "Val@1" "Best@1"
printf "%-6s %-22s %6s %10s %10s\n" "4.0" "global_mlp" "-" "0.814" "0.849"
printf "%-6s %-22s %6s %10s %10s\n" "4.4" "win6_unequal avg" "10" "0.741" "0.786"
for spec in \
  "4.5:mlp_to50:10" \
  "4.6:win6_uneq_mlp:10" \
  "4.7:win6_uneq_conv:10" \
  "4.8:win6_uneq_conv_res:10" \
  "4.9:win6_uneq_conv:20"
do
  id="${spec%%:*}"
  rest="${spec#*:}"
  mode="${rest%%:*}"
  k="${rest##*:}"
  if [ "$mode" = "mlp_to50" ]; then
    f="$LOGDIR/train_${id}_${CFG}_dyn_ctx_ld${ld_tag}_eeg_${mode}_s${SEED}.log"
  else
    f="$LOGDIR/train_${id}_${CFG}_dyn_ctx_ld${ld_tag}_eeg_${mode}_k${k}_s${SEED}.log"
  fi
  printf "%-6s %-22s %6s %10s %10s\n" "$id" "$mode" "$k" "$(_avg_line "$f" val)" "$(_avg_line "$f" best)"
done

echo ""
echo "Tip: tail -f logs/exp4_sup/runner.log"
