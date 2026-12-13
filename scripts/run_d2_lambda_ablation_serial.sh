#!/usr/bin/env bash
# ⑩⑪⑫: λ ablation on ⑧ base (rgb_gauss_lf12 + dyn_ctx). No tanh / no Δ regularizer.
# Does NOT touch ⑨. Run on another GPU in parallel with logs/d2 runner.
# Logs: logs/d2_lambda/ + logs/main_eeg.py/rgb_gauss_lf12_dyn_ctx_ld{0.1,0.25,0.5}/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
LOGDIR="$ROOT/logs/d2_lambda"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"

CFG="rgb_gauss_lf12"
FUSION="dyn_ctx"
# ⑩ 0.1 · ⑪ 0.25 · ⑫ 0.5  (⑧ was λ=1.0)
LAMBDAS="0.1 0.25 0.5"
SUMMARY="$LOGDIR/SUMMARY.txt"

echo "=== D2 lambda ablation on ⑧ base $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "freq_config=$CFG fusion_mode=$FUSION lambdas=[$LAMBDAS]  (no tanh, no delta reg)" | tee -a "$SUMMARY"

for lam in $LAMBDAS; do
  tag="${CFG}_${FUSION}_ld${lam}"
  echo "" | tee -a "$SUMMARY"
  echo "########## ${tag} $(date -Is) ##########" | tee -a "$SUMMARY"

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
