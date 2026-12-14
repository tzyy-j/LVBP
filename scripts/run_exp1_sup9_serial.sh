#!/usr/bin/env bash
# Exp1 补充：⑨ = ⑥底座 + D2 Dyn-ctx λ=1.0，补跑 seed 42 / 2026
# （seed 21 历史已有，默认跳过）
# Logs: logs/exp1_sup9/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOGDIR="$ROOT/logs/exp1_sup9"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

CFG="rgb_disk_lf6_hf6"
FUSION="dyn_ctx"
LAM="1.0"
SEEDS="${EXP1_SUP9_SEEDS:-42 2026}"

echo "=== Exp1-sup ⑨ D2 λ=1.0 seeds=[$SEEDS] start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "running" > "$STATUS"

for seed in $SEEDS; do
  ld_tag="$(echo "$LAM" | tr '.' 'p')"
  tag="1.4_${CFG}_${FUSION}_ld${ld_tag}_s${seed}"
  echo "" | tee -a "$SUMMARY"
  echo "########## ${tag} $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "CURRENT=${tag}" > "$STATUS"

  python main_eeg.py \
    --freq_config "$CFG" \
    --fusion_mode "$FUSION" \
    --lambda_dyn "$LAM" \
    --seeds "$seed" \
    2>&1 | tee "$LOGDIR/train_${tag}.log"

  echo "----- metrics ($tag) -----" | tee -a "$SUMMARY"
  grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag}.log" | tee -a "$SUMMARY" || true
done

echo "" | tee -a "$SUMMARY"
echo "=== Exp1-sup9 ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$STATUS"
echo "View: bash scripts/show_exp1_sup9_results.sh" | tee -a "$SUMMARY"
