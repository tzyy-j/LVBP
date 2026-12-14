#!/usr/bin/env bash
# Shared helpers for show_exp*.sh (source this file).

_extract_block() {
  local logf="$1"
  if [ ! -f "$logf" ]; then
    echo "(no log yet: $logf)"
    return
  fi
  if ! grep -q "All metrics (selected by validation set)" "$logf"; then
    echo "(running / metrics not finished)"
    # show last progress line if any
    tail -n 3 "$logf" 2>/dev/null | sed 's/^/  /' || true
    return
  fi
  # Val block + Best block
  awk '
    /All metrics \(selected by validation set\)/ {p=1}
    /Best metrics/ {p=2}
    p==1 {print}
    p==2 {print}
    /AVG top_5_acc:/ && p==2 {exit}
  ' "$logf"
}

_show_runner() {
  local logdir="$1"
  echo "================ runner status ================"
  if [ -f "$logdir/STATUS.txt" ]; then
    echo -n "STATUS: "; cat "$logdir/STATUS.txt"
  else
    echo "STATUS: (none)"
  fi
  if [ -f "$logdir/runner.pid" ]; then
    local pid
    pid="$(cat "$logdir/runner.pid")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "PID=$pid (alive)"
    else
      echo "PID=$pid (not running)"
    fi
  fi
  if [ -f "$logdir/runner.log" ]; then
    echo "----- runner.log (tail) -----"
    tail -n 25 "$logdir/runner.log"
  fi
}

_avg_line() {
  local logf="$1" which="$2"  # val|best
  [ -f "$logf" ] || { echo "nan"; return; }
  if [ "$which" = "best" ]; then
    awk '/Best metrics/{p=1;next} p&&/AVG top_1_acc:/{for(i=1;i<=NF;i++) if($i~/^[0-9.]+$/){print $i;exit}}' "$logf"
  else
    awk '/All metrics \(selected by validation set\)/{p=1;next} p&&/AVG top_1_acc:/{for(i=1;i<=NF;i++) if($i~/^[0-9.]+$/){print $i;exit}}' "$logf"
  fi
}
