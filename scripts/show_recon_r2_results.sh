#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/recon_r2"
_show_runner "$LOGDIR"
echo ""
echo "================ R2 prior metrics ================"
if [ -f "$LOGDIR/train_r2.log" ]; then
  echo "----- last epochs -----"
  grep -E "epoch=|BEST val_mse|Prior training finished|gamma=" "$LOGDIR/train_r2.log" | tail -n 30 || true
  echo ""
  echo "----- final block -----"
  grep -A 5 "Prior training finished" "$LOGDIR/train_r2.log" || echo "(not finished)"
else
  echo "(no train_r2.log)"
fi
shopt -s nullglob
for d in "$LOGDIR"/20*; do
  [ -f "$d/train.log" ] || continue
  echo "run_dir=$d"
  grep -E "BEST val_mse|epoch=|gamma=" "$d/train.log" | tail -n 5 || true
done
shopt -u nullglob
