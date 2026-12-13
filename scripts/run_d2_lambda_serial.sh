#!/usr/bin/env bash
# ⑩⑪⑫: D2 dyn_ctx lambda ablation on ⑨ base (rgb_disk_lf6_hf6).
# lambda_dyn in {0.1, 0.25, 0.5}; no tanh / no delta regularizer.
# Safe alongside running ⑨ (λ=1): different log dirs (…_ld0p1 etc.).
# Runner: logs/d2_lambda/   Train: logs/main_eeg.py/<cfg>_dyn_ctx_ld*/ 
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOGDIR="$ROOT/logs/d2_lambda"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"

CFG="rgb_disk_lf6_hf6"
FUSION="dyn_ctx"
# ⑩=0.1  ⑪=0.25  ⑫=0.5
LAMBDAS="0.1 0.25 0.5"
SUMMARY="$LOGDIR/SUMMARY.txt"

echo "=== D2 lambda ablation start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES base=$CFG ===" | tee "$SUMMARY"
echo "⑩⑪⑫: dyn_ctx only; no RN50 re-extract; no tanh/reg." | tee -a "$SUMMARY"

for lam in $LAMBDAS; do
  ld_tag="$(echo "$lam" | tr '.' 'p')"
  tag="${CFG}_${FUSION}_ld${ld_tag}"
  echo "" | tee -a "$SUMMARY"
  echo "########## ${tag} $(date -Is) ##########" | tee -a "$SUMMARY"

  echo "[train] --freq_config $CFG --fusion_mode $FUSION --lambda_dyn $lam" | tee -a "$SUMMARY"
  python main_eeg.py \
    --freq_config "$CFG" \
    --fusion_mode "$FUSION" \
    --lambda_dyn "$lam" \
    2>&1 | tee "$LOGDIR/train_${tag}.log"

  echo "----- metrics ($tag) -----" | tee -a "$SUMMARY"
  grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag}.log" | tee -a "$SUMMARY" || true

  latest_log="$(ls -t "$ROOT/logs/main_eeg.py/${tag}"/*/*.log 2>/dev/null | head -n 1 || true)"
  echo "main_eeg_log=$latest_log" | tee -a "$SUMMARY"
done

echo "" | tee -a "$SUMMARY"
echo "=== ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "View: bash scripts/show_d2_lambda_results.sh" | tee -a "$SUMMARY"
