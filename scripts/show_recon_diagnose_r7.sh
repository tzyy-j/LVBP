#!/usr/bin/env bash
# Show R7 diagnose D1/D2/D3 summary.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "STATUS=$(cat logs/recon_diagnose_r7/STATUS.txt 2>/dev/null || echo '(none)')"
BASE="${1:-}"
if [ -z "$BASE" ]; then
  if [ -f logs/recon_diagnose_r7/CURRENT.txt ]; then
    BASE="$(cat logs/recon_diagnose_r7/CURRENT.txt)"
  else
    shopt -s nullglob
    cands=("$ROOT"/logs/recon_diagnose_r7/20*)
    shopt -u nullglob
    if [ ${#cands[@]} -eq 0 ]; then echo "(no diagnose runs)"; exit 0; fi
    BASE="$(ls -dt "${cands[@]}" | head -n 1)"
  fi
fi
echo "BASE=$BASE"
echo ""
if [ -f "$BASE/SUMMARY.txt" ]; then
  cat "$BASE/SUMMARY.txt"
fi
if [ -f "$BASE/report.json" ]; then
  echo ""
  python - <<PY
import json
r=json.load(open(r"""$BASE/report.json""",encoding="utf-8"))
print("----- quick table -----")
print("{:<16} {:>8} {:>6} {:>6} {:>10} {:>10}".format(
    "exp","cos","2way","top1","pred_norm","tgt_norm"))
for k in ("d1","d2","d3"):
    if k not in r: continue
    x=r[k]
    print("{:<16} {:>8.4f} {:>6.3f} {:>6.3f} {:>10.4f} {:>10.4f}".format(
        x["name"], x["cos_mean"], x["two_way"], x["top1"],
        x["pred_norm_mean"], x["target_norm_mean"]))
if "d1" in r and "d2" in r:
    print("D2-D1 Δcos={:.4f}".format(r["d2"]["cos_mean"]-r["d1"]["cos_mean"]))
if "d1" in r and "d3" in r:
    print("D3-D1 Δcos={:.4f} (R1-R7)".format(r["d3"]["cos_mean"]-r["d1"]["cos_mean"]))
peek=r.get("r7_history_norm_peek") or {}
if peek:
    print("history peek:", peek)
PY
fi
