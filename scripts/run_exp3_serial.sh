#!/usr/bin/env bash
# Exp3: CLIP Layer3+Layer4 hierarchical fusion × frequency fusion (底座 ⑥ 6LF+6HF).
# 3.1 Layer4 only (对照) | 3.2 concat | 3.3 weighted | 3.4 D2 λ=0.1 on better of 3.2/3.3
# Seed=21. Logs: logs/exp3/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
LOGDIR="$ROOT/logs/exp3"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

CFG="rgb_disk_lf6_hf6"
SEED="${EXP3_SEED:-21}"

avg_top1() {
  local logf="$1"
  if [ ! -f "$logf" ]; then
    echo "nan"
    return
  fi
  # First AVG top_1 after "All metrics (selected by validation set)"
  awk '
    /All metrics \(selected by validation set\)/ {hit=1; next}
    hit && /AVG top_1_acc:/ {
      for (i=1;i<=NF;i++) if ($i ~ /^[0-9.]+$/) { print $i; exit }
    }
  ' "$logf"
}

echo "=== Exp3 L3+L4 × freq start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES seed=$SEED ===" | tee "$SUMMARY"
echo "running" > "$STATUS"

# ---- extract L3L4 once ----
echo "" | tee -a "$SUMMARY"
echo "########## extract L3L4 $(date -Is) ##########" | tee -a "$SUMMARY"
echo "CURRENT=extract_l3l4" > "$STATUS"
python preprocess/process_image_l3l4.py --config "$CFG" 2>&1 | tee "$LOGDIR/extract_l3l4_${CFG}.log"

# ---- 3.1 baseline: L4 only, Static (reuse existing MultiFreq features) ----
tag31="3.1_${CFG}_static_s${SEED}"
echo "" | tee -a "$SUMMARY"
echo "########## ${tag31} $(date -Is) ##########" | tee -a "$SUMMARY"
echo "CURRENT=${tag31}" > "$STATUS"
python main_eeg.py \
  --freq_config "$CFG" \
  --fusion_mode static \
  --layer_fuse none \
  --seeds "$SEED" \
  2>&1 | tee "$LOGDIR/train_${tag31}.log"
grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag31}.log" | tee -a "$SUMMARY" || true

# ---- 3.2 concat L3+L4 ----
tag32="3.2_${CFG}_static_lfuse_concat_s${SEED}"
echo "" | tee -a "$SUMMARY"
echo "########## ${tag32} $(date -Is) ##########" | tee -a "$SUMMARY"
echo "CURRENT=${tag32}" > "$STATUS"
python main_eeg.py \
  --freq_config "$CFG" \
  --fusion_mode static \
  --layer_fuse concat \
  --seeds "$SEED" \
  2>&1 | tee "$LOGDIR/train_${tag32}.log"
grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag32}.log" | tee -a "$SUMMARY" || true

# ---- 3.3 weighted L3+L4 ----
tag33="3.3_${CFG}_static_lfuse_weighted_s${SEED}"
echo "" | tee -a "$SUMMARY"
echo "########## ${tag33} $(date -Is) ##########" | tee -a "$SUMMARY"
echo "CURRENT=${tag33}" > "$STATUS"
python main_eeg.py \
  --freq_config "$CFG" \
  --fusion_mode static \
  --layer_fuse weighted \
  --seeds "$SEED" \
  2>&1 | tee "$LOGDIR/train_${tag33}.log"
grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag33}.log" | tee -a "$SUMMARY" || true

# ---- 3.4 D2 λ=0.1 on better of 3.2 / 3.3 ----
a32="$(avg_top1 "$LOGDIR/train_${tag32}.log")"
a33="$(avg_top1 "$LOGDIR/train_${tag33}.log")"
echo "pick 3.4 base: 3.2 ValAVG=$a32  3.3 ValAVG=$a33" | tee -a "$SUMMARY"
better="concat"
better_tag="$tag32"
# awk compare floats
pick="$(python - <<PY
a, b = "$a32", "$a33"
try:
    fa, fb = float(a), float(b)
except Exception:
    print("concat"); raise SystemExit
print("weighted" if fb > fa else "concat")
PY
)"
better="$pick"
tag34="3.4_${CFG}_dyn_ctx_ld0p1_lfuse_${better}_s${SEED}"
echo "" | tee -a "$SUMMARY"
echo "########## ${tag34} (base=${better}) $(date -Is) ##########" | tee -a "$SUMMARY"
echo "CURRENT=${tag34}" > "$STATUS"
python main_eeg.py \
  --freq_config "$CFG" \
  --fusion_mode dyn_ctx \
  --lambda_dyn 0.1 \
  --layer_fuse "$better" \
  --seeds "$SEED" \
  2>&1 | tee "$LOGDIR/train_${tag34}.log"
grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag34}.log" | tee -a "$SUMMARY" || true

echo "" | tee -a "$SUMMARY"
echo "=== Exp3 ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$STATUS"
echo "View: bash scripts/show_exp3_results.sh" | tee -a "$SUMMARY"
