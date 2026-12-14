#!/usr/bin/env bash
# Show Exp3 completed / in-progress metrics. Safe while runner is live.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/exp3"
_show_runner "$LOGDIR"

SEED="${EXP3_SEED:-21}"
CFG="rgb_disk_lf6_hf6"

echo ""
echo "================ Exp3 per-job metrics ================"

for f in \
  "$LOGDIR/train_3.1_${CFG}_static_s${SEED}.log" \
  "$LOGDIR/train_3.2_${CFG}_static_lfuse_concat_s${SEED}.log" \
  "$LOGDIR/train_3.3_${CFG}_static_lfuse_weighted_s${SEED}.log"
do
  echo ""
  echo "########## $(basename "$f") ##########"
  _extract_block "$f"
done

# 3.4 may be concat or weighted
echo ""
echo "########## 3.4 D2 on better L3L4 ##########"
shopt -s nullglob
found=0
for f in "$LOGDIR"/train_3.4_${CFG}_dyn_ctx_ld0p1_lfuse_*_s${SEED}.log; do
  found=1
  echo "--- $(basename "$f") ---"
  _extract_block "$f"
done
shopt -u nullglob
if [ "$found" -eq 0 ]; then
  echo "(no 3.4 log yet)"
fi

echo ""
echo "================ compact Val / Best Top-1 ================"
printf "%-6s %-50s %10s %10s\n" "id" "log" "Val@1" "Best@1"
for f in "$LOGDIR"/train_3.*.log; do
  [ -f "$f" ] || continue
  base="$(basename "$f")"
  id="${base%%_*}"
  v="$(_avg_line "$f" val)"
  b="$(_avg_line "$f" best)"
  printf "%-6s %-50s %10s %10s\n" "$id" "$base" "$v" "$b"
done

echo ""
echo "Tip: live follow -> tail -f logs/exp3/runner.log"
