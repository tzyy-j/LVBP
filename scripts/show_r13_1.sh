#!/usr/bin/env bash
# Show R13.1 CLIP-supervised retrieval status + metrics.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LOGDIR="$ROOT/logs/r13_1"
echo "================ R13.1 CLIP retrieval ================"
if [ -f "$LOGDIR/STATUS.txt" ]; then echo -n "STATUS: "; cat "$LOGDIR/STATUS.txt"; fi
if [ -f "$LOGDIR/ckpt_root.txt" ]; then echo -n "ckpt_root: "; cat "$LOGDIR/ckpt_root.txt"; fi
echo ""
if [ -f "$LOGDIR/SUMMARY.txt" ]; then
  echo "----- SUMMARY -----"
  cat "$LOGDIR/SUMMARY.txt"
  echo ""
fi
echo "----- train logs (tail metrics) -----"
shopt -s nullglob
for f in "$LOGDIR"/train_r13_clip_*.log; do
  echo "### $(basename "$f") ###"
  grep -E "AVG top_1|AVG top_5|AVG two_way|AVG val|top_1_accs|two_way_accs|Test metrics|normalize_embeds|contrastive_temp|TEST \(select" "$f" | tail -n 50 || true
  echo ""
done
shopt -u nullglob

# also peek latest main_eeg r13_clip run
echo "----- latest main_eeg r13_clip all_metrics.csv -----"
shopt -s nullglob
CSV=( "$ROOT"/logs/main_eeg.py/r13_clip_*/**/all_metrics.csv )
if [ ${#CSV[@]} -gt 0 ]; then
  LATEST="$(ls -1t "${CSV[@]}" 2>/dev/null | head -n1 || true)"
  if [ -n "$LATEST" ]; then
    echo "$LATEST"
    python - <<PY
import pandas as pd
df = pd.read_csv(r"""$LATEST""")
cols = [c for c in df.columns if "top1" in c or "top5" in c or "2way" in c]
print(df[cols].describe() if cols else df.head())
if "test_top1_acc" in df.columns:
    print("mean test_top1_acc (val-selected):", float(df["test_top1_acc"].mean()))
if "test_2way_acc" in df.columns:
    print("mean test_2way_acc:", float(df["test_2way_acc"].mean()))
PY
  fi
fi
shopt -u nullglob
