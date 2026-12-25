#!/usr/bin/env bash
# Show R14-0 diagnosis outputs.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "STATUS=$(cat logs/r14_0/STATUS.txt 2>/dev/null || echo '(none)')"
OUT="${1:-}"
if [ -z "$OUT" ]; then
  if [ -f logs/r14_0/CURRENT.txt ]; then
    OUT="$(cat logs/r14_0/CURRENT.txt)"
  else
    OUT="$(ls -dt logs/r14_0/*_sub* 2>/dev/null | head -n1 || true)"
  fi
fi
echo "OUT=$OUT"
echo ""
if [ -z "$OUT" ] || [ ! -d "$OUT" ]; then
  echo "(no run yet)"
  exit 0
fi
if [ -f "$OUT/SUMMARY.txt" ]; then
  echo "----- SUMMARY (tail) -----"
  tail -n 30 "$OUT/SUMMARY.txt" || true
  echo ""
fi
echo "----- diagnosis_summary (key metrics) -----"
if [ -f "$OUT/diagnosis_summary.json" ]; then
  export SHOW_R14_OUT="$OUT"
  python - <<'PY'
import json, os
d = json.load(open(os.path.join(os.environ["SHOW_R14_OUT"], "diagnosis_summary.json"), encoding="utf-8"))
for k in sorted(x for x in d if x.startswith(("e1_", "e2_", "e3_", "e4_"))):
    print("%s: %s" % (k, d[k]))
print("subject:", d.get("subject"), "image_space:", d.get("image_space"))
PY
fi
echo ""
echo "----- files -----"
ls -lh "$OUT"/*.png "$OUT"/*.csv 2>/dev/null || ls -lh "$OUT" | head
