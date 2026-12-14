#!/usr/bin/env bash
# One-shot view of Exp1/2/3: current job + finished Val/Best Top-1.
# Safe to run anytime (including mid-run / after disconnect).
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

echo "################################################################"
echo "# ALL EXPERIMENTS STATUS  $(date -Is)"
echo "################################################################"

for exp in exp1 exp2 exp3; do
  echo ""
  echo "================ ${exp} ================"
  d="$ROOT/logs/$exp"
  if [ ! -d "$d" ]; then
    echo "(not started)"
    continue
  fi
  if [ -f "$d/STATUS.txt" ]; then
    echo -n "STATUS: "; cat "$d/STATUS.txt"
  fi
  if [ -f "$d/runner.pid" ]; then
    pid="$(cat "$d/runner.pid")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "PID=$pid alive"
    else
      echo "PID=$pid dead"
    fi
  fi
  echo "----- finished Val/Best Top-1 -----"
  printf "  %-55s %8s %8s\n" "log" "Val@1" "Best@1"
  shopt -s nullglob
  for f in "$d"/train_*.log; do
    v="$(_avg_line "$f" val)"
    b="$(_avg_line "$f" best)"
    # only print if at least Val finished
    if [ "$v" != "nan" ] && [ -n "$v" ]; then
      printf "  %-55s %8s %8s\n" "$(basename "$f")" "$v" "$b"
    else
      printf "  %-55s %8s %8s\n" "$(basename "$f")" "(run)" "-"
    fi
  done
  shopt -u nullglob
done

echo ""
echo "Detail: bash scripts/show_exp1_results.sh | show_exp2_results.sh | show_exp3_results.sh"
echo "Live:   tail -f logs/exp{1,2,3}/runner.log"
