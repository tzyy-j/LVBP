#!/usr/bin/env bash
# Exp2: frequency-view design on RGB disk; train with D2 dyn_ctx λ=1.0, seed=21.
# Priority order: 2.1.a → 2.4.a → 2.11.a → 2.5.a → 2.6.a → (optional rest)
# Logs: logs/exp2/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOGDIR="$ROOT/logs/exp2"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

SEED="${EXP2_SEED:-21}"
FUSION="dyn_ctx"
LAM="${EXP2_LAMBDA:-1.0}"

# id:config  (priority ★★★ first, then ★★ / ★)
JOBS=(
  "2.1.a:rgb_disk_lf8_hf4"
  "2.4.a:rgb_disk_lf4_mf4_hf4"
  "2.11.a:rgb_disk_lf6_hf6_enhance"
  "2.5.a:rgb_disk_lf6_hf4"
  "2.6.a:rgb_disk_lf10_hf6"
  "2.2.a:rgb_disk_lf9_hf3"
  "2.3.a:rgb_disk_lf4_hf8"
  "2.9.a:rgb_disk_lf6_hf6_redesign"
  "2.10.a:rgb_butter_lf6_hf6"
  "2.7.a:rgb_disk_lf8_hf6"
  "2.8.a:rgb_disk_lf6_hf8"
)

# Optional: EXP2_ONLY="2.1.a 2.4.a 2.11.a" to truncate
if [ -n "${EXP2_ONLY:-}" ]; then
  FILTERED=()
  for job in "${JOBS[@]}"; do
    id="${job%%:*}"
    for want in $EXP2_ONLY; do
      if [ "$id" = "$want" ]; then
        FILTERED+=("$job")
      fi
    done
  done
  JOBS=("${FILTERED[@]}")
fi

echo "=== Exp2 freq-view D2 start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES seed=$SEED lambda=$LAM ===" | tee "$SUMMARY"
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
echo "=== Exp2 ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$STATUS"
echo "View: bash scripts/show_exp2_results.sh" | tee -a "$SUMMARY"
