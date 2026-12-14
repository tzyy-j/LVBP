#!/usr/bin/env bash
# Exp3 补充：不对称层次融合，底座=⑨（⑥频域 + D2 λ=1.0）
# 3.5 asym:   LF=L4×逐维 softplus 缩放；HF=L3||L4 → Linear → 1024
# 3.6 asym_w: LF 同上；HF=L3/L4 各自映射后可学习加权
# Seed=21. Logs: logs/exp3_sup/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
LOGDIR="$ROOT/logs/exp3_sup"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

CFG="rgb_disk_lf6_hf6"
SEED="${EXP3_SUP_SEED:-21}"
FUSION="dyn_ctx"
LAM="1.0"

echo "=== Exp3-sup asym on ⑨ start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "running" > "$STATUS"

echo "" | tee -a "$SUMMARY"
echo "########## extract L3L4 $(date -Is) ##########" | tee -a "$SUMMARY"
echo "CURRENT=extract_l3l4" > "$STATUS"
python preprocess/process_image_l3l4.py --config "$CFG" 2>&1 | tee "$LOGDIR/extract_l3l4_${CFG}.log"

ld_tag="$(echo "$LAM" | tr '.' 'p')"

# 3.5
tag35="3.5_${CFG}_${FUSION}_ld${ld_tag}_lfuse_asym_s${SEED}"
echo "" | tee -a "$SUMMARY"
echo "########## ${tag35} $(date -Is) ##########" | tee -a "$SUMMARY"
echo "CURRENT=${tag35}" > "$STATUS"
python main_eeg.py \
  --freq_config "$CFG" \
  --fusion_mode "$FUSION" \
  --lambda_dyn "$LAM" \
  --layer_fuse asym \
  --seeds "$SEED" \
  2>&1 | tee "$LOGDIR/train_${tag35}.log"
grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag35}.log" | tee -a "$SUMMARY" || true

# 3.6
tag36="3.6_${CFG}_${FUSION}_ld${ld_tag}_lfuse_asym_w_s${SEED}"
echo "" | tee -a "$SUMMARY"
echo "########## ${tag36} $(date -Is) ##########" | tee -a "$SUMMARY"
echo "CURRENT=${tag36}" > "$STATUS"
python main_eeg.py \
  --freq_config "$CFG" \
  --fusion_mode "$FUSION" \
  --lambda_dyn "$LAM" \
  --layer_fuse asym_w \
  --seeds "$SEED" \
  2>&1 | tee "$LOGDIR/train_${tag36}.log"
grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag36}.log" | tee -a "$SUMMARY" || true

echo "" | tee -a "$SUMMARY"
echo "=== Exp3-sup ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$STATUS"
echo "View: bash scripts/show_exp3_sup_results.sh" | tee -a "$SUMMARY"
