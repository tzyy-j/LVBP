#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/recon_prep"
echo "================ recon Stage1 retrieval ================"
if [ -f "$LOGDIR/STATUS_retrieval.txt" ]; then echo -n "STATUS: "; cat "$LOGDIR/STATUS_retrieval.txt"; fi
if [ -f "$LOGDIR/ckpt_root.txt" ]; then echo -n "ckpt_root: "; cat "$LOGDIR/ckpt_root.txt"; fi
echo "----- runner_retrieval.log (tail) -----"
tail -n 30 "$LOGDIR/runner_retrieval.log" 2>/dev/null || echo "(no runner_retrieval.log)"
echo ""
echo "----- Val/Best metrics -----"
shopt -s nullglob
for f in "$LOGDIR"/train_retrieval_*.log; do
  echo "### $(basename "$f") ###"
  _extract_block "$f"
done
shopt -u nullglob
