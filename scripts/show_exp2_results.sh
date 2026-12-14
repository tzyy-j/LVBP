#!/usr/bin/env bash
# Show Exp2 completed / in-progress metrics. Safe while runner is live.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/exp2"
_show_runner "$LOGDIR"

JOBS=(
  "2.1.a:rgb_disk_lf8_hf4"
  "2.4.a:rgb_disk_lf4_mf4_hf4"
  "2.11.a:rgb_disk_lf6_hf6_enhance"
  "2.5.a:rgb_disk_lf6_hf4"
  "2.6.a:rgb_disk_lf10_hf6"
  "2.2.a:rgb_disk_lf9_hf3"
  "2.3.a:rgb_disk_lf4_hf8"
  "2.9.a:rgb_disk_lf6_hf6_redesign"
  "2.10.a:rgb_butter_lf6_hf6"
  "2.7.a:rgb_disk_lf8_hf6"
  "2.8.a:rgb_disk_lf6_hf8"
)

SEED="${EXP2_SEED:-21}"
LAM="${EXP2_LAMBDA:-1.0}"
ld_tag="$(echo "$LAM" | tr '.' 'p')"

echo ""
echo "================ Exp2 per-job metrics (D2 λ=${LAM} seed=${SEED}) ================"
echo "Anchor ⑨ rgb_disk_lf6_hf6 Best AVG top_1 ≈ 0.849"

for job in "${JOBS[@]}"; do
  id="${job%%:*}"
  cfg="${job##*:}"
  tag="${id}_${cfg}_dyn_ctx_ld${ld_tag}_s${SEED}"
  echo ""
  echo "########## ${id} ${cfg} ##########"
  f="$LOGDIR/train_${tag}.log"
  _extract_block "$f"
done

echo ""
echo "================ compact Val / Best Top-1 ================"
printf "%-8s %-36s %10s %10s\n" "id" "config" "Val@1" "Best@1"
for job in "${JOBS[@]}"; do
  id="${job%%:*}"
  cfg="${job##*:}"
  tag="${id}_${cfg}_dyn_ctx_ld${ld_tag}_s${SEED}"
  f="$LOGDIR/train_${tag}.log"
  v="$(_avg_line "$f" val)"
  b="$(_avg_line "$f" best)"
  printf "%-8s %-36s %10s %10s\n" "$id" "$cfg" "$v" "$b"
done

echo ""
echo "Tip: live follow -> tail -f logs/exp2/runner.log"
