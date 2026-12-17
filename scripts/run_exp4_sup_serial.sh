#!/usr/bin/env bash
# Exp4 补充：恢复可学习时间编码（图像侧固定 ⑨）
# 4.5 mlp_to50 | 4.6 win6_uneq_mlp | 4.7 win6_uneq_conv | 4.8 conv+res | 4.9 conv k=20
# Seed=21. Logs: logs/exp4_sup/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
LOGDIR="$ROOT/logs/exp4_sup"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

CFG="rgb_disk_lf6_hf6"
FUSION="dyn_ctx"
LAM="1.0"
SEED="${EXP4_SUP_SEED:-21}"

# id:mode:pool_k   (pool_k ignored for mlp_to50)
JOBS=(
  "4.5:mlp_to50:10"
  "4.6:win6_uneq_mlp:10"
  "4.7:win6_uneq_conv:10"
  "4.8:win6_uneq_conv_res:10"
  "4.9:win6_uneq_conv:20"
)

echo "=== Exp4-sup temporal encode start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "image=⑨ $CFG $FUSION λ=$LAM seed=$SEED" | tee -a "$SUMMARY"
echo "running" > "$STATUS"

for job in "${JOBS[@]}"; do
  id="${job%%:*}"
  rest="${job#*:}"
  mode="${rest%%:*}"
  k="${rest##*:}"
  ld_tag="$(echo "$LAM" | tr '.' 'p')"

  if [ "$mode" = "mlp_to50" ]; then
    tag="${id}_${CFG}_${FUSION}_ld${ld_tag}_eeg_${mode}_s${SEED}"
    extra=()
  else
    tag="${id}_${CFG}_${FUSION}_ld${ld_tag}_eeg_${mode}_k${k}_s${SEED}"
    extra=(--eeg_pool_len "$k")
  fi

  echo "" | tee -a "$SUMMARY"
  echo "########## ${tag} $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "CURRENT=${tag}" > "$STATUS"

  python main_eeg.py \
    --freq_config "$CFG" \
    --fusion_mode "$FUSION" \
    --lambda_dyn "$LAM" \
    --eeg_temporal "$mode" \
    --seeds "$SEED" \
    "${extra[@]}" \
    2>&1 | tee "$LOGDIR/train_${tag}.log"

  echo "----- metrics ($tag) -----" | tee -a "$SUMMARY"
  grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag}.log" | tee -a "$SUMMARY" || true
done

echo "" | tee -a "$SUMMARY"
echo "=== Exp4-sup ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$STATUS"
echo "View: bash scripts/show_exp4_sup_results.sh" | tee -a "$SUMMARY"
