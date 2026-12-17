#!/usr/bin/env bash
# Exp4: EEG temporal windowing on image baseline ⑨ (rgb_disk_lf6_hf6 + D2 λ=1.0)
# Default serial: 4.1 → 4.3 → 4.4
#   4.2 skipped (numerically redundant with 4.1 under shared spatial + same pool boundaries);
#   set EXP4_INCLUDE_42=1 to also run 4.2.
# Does NOT change default eeg_temporal=global_mlp for other runners.
# Logs: logs/exp4/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
LOGDIR="$ROOT/logs/exp4"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

CFG="rgb_disk_lf6_hf6"
FUSION="dyn_ctx"
LAM="1.0"
SEED="${EXP4_SEED:-21}"
POOL_K="${EXP4_POOL_LEN:-10}"

# id:eeg_temporal
JOBS=(
  "4.1:pool50"
  "4.3:win6_equal_overlap"
  "4.4:win6_unequal_overlap"
)
if [ "${EXP4_INCLUDE_42:-0}" = "1" ]; then
  JOBS=(
    "4.1:pool50"
    "4.2:win5_nonoverlap"
    "4.3:win6_equal_overlap"
    "4.4:win6_unequal_overlap"
  )
fi

echo "=== Exp4 EEG temporal start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "image=⑨ $CFG $FUSION λ=$LAM seed=$SEED | skip 4.0 (use historical ⑨)" | tee -a "$SUMMARY"
echo "running" > "$STATUS"

for job in "${JOBS[@]}"; do
  id="${job%%:*}"
  mode="${job##*:}"
  ld_tag="$(echo "$LAM" | tr '.' 'p')"
  if [ "$mode" = "pool50" ]; then
    tag="${id}_${CFG}_${FUSION}_ld${ld_tag}_eeg_${mode}_s${SEED}"
  else
    tag="${id}_${CFG}_${FUSION}_ld${ld_tag}_eeg_${mode}_k${POOL_K}_s${SEED}"
  fi

  echo "" | tee -a "$SUMMARY"
  echo "########## ${tag} $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "CURRENT=${tag}" > "$STATUS"

  extra=()
  if [ "$mode" != "pool50" ]; then
    extra+=(--eeg_pool_len "$POOL_K")
  fi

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
echo "=== Exp4 ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$STATUS"
echo "View: bash scripts/show_exp4_results.sh" | tee -a "$SUMMARY"
