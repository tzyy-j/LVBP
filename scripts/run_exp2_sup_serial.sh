#!/usr/bin/env bash
# Exp2 补充：路数上限 / 中频
# 2.12 12LF+6HF | 2.13 12LF+8HF | 2.14 6LF+6MF+6HF
# 底座同⑨：D2 dyn_ctx λ=1.0，seed=21
# Logs: logs/exp2_sup/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOGDIR="$ROOT/logs/exp2_sup"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

SEED="${EXP2_SUP_SEED:-21}"
FUSION="dyn_ctx"
LAM="${EXP2_SUP_LAMBDA:-1.0}"

JOBS=(
  "2.12:rgb_disk_lf12_hf6"
  "2.13:rgb_disk_lf12_hf8"
  "2.14:rgb_disk_lf6_mf6_hf6"
)

echo "=== Exp2-sup start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES seed=$SEED lambda=$LAM ===" | tee "$SUMMARY"
echo "running" > "$STATUS"

for job in "${JOBS[@]}"; do
  id="${job%%:*}"
  cfg="${job##*:}"
  ld_tag="$(echo "$LAM" | tr '.' 'p')"
  tag="${id}_${cfg}_${FUSION}_ld${ld_tag}_s${SEED}"

  echo "" | tee -a "$SUMMARY"
  echo "########## ${tag} $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "CURRENT=${tag}" > "$STATUS"

  echo "[1/2] extract: $cfg" | tee -a "$SUMMARY"
  python preprocess/process_image.py --config "$cfg" 2>&1 | tee "$LOGDIR/extract_${cfg}.log"

  echo "[2/2] train D2: $cfg" | tee -a "$SUMMARY"
  python main_eeg.py \
    --freq_config "$cfg" \
    --fusion_mode "$FUSION" \
    --lambda_dyn "$LAM" \
    --seeds "$SEED" \
    2>&1 | tee "$LOGDIR/train_${tag}.log"

  echo "----- metrics ($tag) -----" | tee -a "$SUMMARY"
  grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag}.log" | tee -a "$SUMMARY" || true
done

echo "" | tee -a "$SUMMARY"
echo "=== Exp2-sup ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$STATUS"
echo "View: bash scripts/show_exp2_sup_results.sh" | tee -a "$SUMMARY"
