#!/usr/bin/env bash
# R14-A-G training only (fixed global). Does not touch R13 SDXL / R14-1.
#
#   CUDA_VISIBLE_DEVICES=3 bash scripts/run_recon_r14_a.sh
#   SMOKE=1 CUDA_VISIBLE_DEVICES=3 bash scripts/run_recon_r14_a.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
TARGET_PT="${TARGET_PT:-logs/r14_cache/image_fused_rn50.pt}"
CKPT_ROOT="${CKPT_ROOT:-}"
if [ -z "$CKPT_ROOT" ] && [ -f logs/recon_prep/ckpt_root.txt ]; then
  CKPT_ROOT="$(cat logs/recon_prep/ckpt_root.txt)"
fi
SUBJECTS="${SUBJECTS:-1-10}"
N_TEMPORAL="${N_TEMPORAL:-6}"
EPOCHS="${EPOCHS:-100}"
BS="${BS:-256}"
SEED="${SEED:-21}"
SMOKE="${SMOKE:-0}"
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
BASE="logs/recon_exp_r14_a/${STAMP}"
mkdir -p "$BASE" logs/recon_exp_r14_a logs/r14_cache

echo "$BASE" > logs/recon_exp_r14_a/CURRENT.txt
echo "running" > logs/recon_exp_r14_a/STATUS.txt
SUMMARY="$BASE/SUMMARY.txt"
echo "=== R14-A-G start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES smoke=$SMOKE ===" | tee "$SUMMARY"

if [ ! -f "$TARGET_PT" ]; then
  if [ -z "$CKPT_ROOT" ]; then
    echo "ERROR: need CKPT_ROOT to build fused RN50 cache" | tee -a "$SUMMARY"
    exit 1
  fi
  echo "caching fused RN50 from $CKPT_ROOT ..." | tee -a "$SUMMARY"
  python scripts/r14_cache_fused_rn50.py \
    --ckpt_root "$CKPT_ROOT" \
    --out_pt "$TARGET_PT" \
    2>&1 | tee "$BASE/cache_fused.log" | tee -a "$SUMMARY"
fi

OUT="$BASE/R14-A-G"
mkdir -p "$OUT"
EXTRA=()
if [ "$SMOKE" = "1" ]; then EXTRA+=(--smoke); fi
python scripts/recon_train_r14_a.py \
  --mode r14_a_g \
  --target_pt "$TARGET_PT" \
  --subjects "$SUBJECTS" \
  --n_temporal "$N_TEMPORAL" \
  --out_dir "$OUT" \
  --epochs "$EPOCHS" \
  --batch_size "$BS" \
  --seed "$SEED" \
  "${EXTRA[@]}" \
  2>&1 | tee "$OUT/runner.log" | tee -a "$SUMMARY"

echo "=== R14-A-G DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > logs/recon_exp_r14_a/STATUS.txt
echo "View: bash scripts/show_recon_r14_a.sh" | tee -a "$SUMMARY"
