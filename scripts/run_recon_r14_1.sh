#!/usr/bin/env bash
# R14-1A/B/C training. Independent of R13 SDXL (writes logs/recon_exp_r14_1 only).
#
#   CUDA_VISIBLE_DEVICES=3 bash scripts/run_recon_r14_1.sh
#   SMOKE=1 CUDA_VISIBLE_DEVICES=3 bash scripts/run_recon_r14_1.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
FEATURE_DIR="${FEATURE_DIR:-logs/recon_cache/features}"
TARGET_PT="${TARGET_PT:-logs/r14_cache/image_fused_rn50.pt}"
CKPT_ROOT="${CKPT_ROOT:-}"
if [ -z "$CKPT_ROOT" ] && [ -f logs/recon_prep/ckpt_root.txt ]; then
  CKPT_ROOT="$(cat logs/recon_prep/ckpt_root.txt)"
fi
EPOCHS="${EPOCHS:-100}"
BS="${BS:-512}"
SEED="${SEED:-21}"
SMOKE="${SMOKE:-0}"
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
BASE="logs/recon_exp_r14_1/${STAMP}"
mkdir -p "$BASE" logs/recon_exp_r14_1 logs/r14_cache

echo "$BASE" > logs/recon_exp_r14_1/CURRENT.txt
echo "running" > logs/recon_exp_r14_1/STATUS.txt
SUMMARY="$BASE/SUMMARY.txt"
echo "=== R14-1 start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES smoke=$SMOKE ===" | tee "$SUMMARY"

# 1) fused RN50 cache (true get_image_feature)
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

run_one() {
  local id="$1" mode="$2"
  local out="$BASE/$id"
  mkdir -p "$out"
  echo "" | tee -a "$SUMMARY"
  echo "########## $id $mode $(date -Is) ##########" | tee -a "$SUMMARY"
  EXTRA=()
  if [ "$SMOKE" = "1" ]; then EXTRA+=(--smoke); fi
  python scripts/recon_train_r14_1.py \
    --mode "$mode" \
    --feature_dir "$FEATURE_DIR" \
    --target_pt "$TARGET_PT" \
    --out_dir "$out" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --seed "$SEED" \
    "${EXTRA[@]}" \
    2>&1 | tee "$out/runner.log" | tee -a "$BASE/runner_all.log"
}

run_one R14-1A r14_1a
run_one R14-1B r14_1b
run_one R14-1C r14_1c

echo "=== R14-1 DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > logs/recon_exp_r14_1/STATUS.txt
echo "View: bash scripts/show_recon_r14_1.sh" | tee -a "$SUMMARY"
