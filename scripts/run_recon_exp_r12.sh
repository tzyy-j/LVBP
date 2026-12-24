#!/usr/bin/env bash
# R12.1–R12.4 feature-level training (no SDXL). Does not touch R1–R11 logs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

FEATURE_DIR="${FEATURE_DIR:-logs/recon_cache/features}"
SPLIT="${SPLIT:-logs/recon_cache/split_manifest.json}"
SEED="${SEED:-21}"
EPOCHS="${EPOCHS:-100}"
BS="${BS:-512}"
LR="${LR:-1e-4}"
R8_CKPT="${R8_CKPT:-logs/recon_exp_r8_r11/2026-12-24-03-37/R8.2/model_best_semantic.pth}"
R10_CKPT="${R10_CKPT:-logs/recon_exp_r8_r11/2026-12-24-03-37/R10-A/model_best_semantic.pth}"
SKIP_DONE="${SKIP_DONE:-1}"
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
BASE="logs/recon_exp_r12/${STAMP}"
mkdir -p "$BASE" logs/recon_exp_r12

echo "$BASE" > logs/recon_exp_r12/CURRENT.txt
echo "running" > logs/recon_exp_r12/STATUS.txt
SUMMARY="$BASE/SUMMARY.txt"
echo "=== Exp-R12 start $(date -Is) GPU=${CUDA_VISIBLE_DEVICES:-?} base=$BASE ===" | tee "$SUMMARY"

done_ck() {
  local out="$1"
  [ -f "$out/model_best_semantic.pth" ] && [ -f "$out/history.json" ] || return 1
}

run_one() {
  local id="$1" mode="$2"
  shift 2
  local extra=("$@")
  local out="$BASE/$id"
  mkdir -p "$out"
  if [ "$SKIP_DONE" = "1" ] && done_ck "$out"; then
    echo "SKIP $id (done)" | tee -a "$SUMMARY"
    return 0
  fi
  echo "" | tee -a "$SUMMARY"
  echo "########## $id mode=$mode $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "running:$id" > logs/recon_exp_r12/STATUS.txt
  python scripts/recon_train_r12.py \
    --mode "$mode" \
    --feature_dir "$FEATURE_DIR" \
    --split_manifest "$SPLIT" \
    --r8_ckpt "$R8_CKPT" \
    --r10_ckpt "$R10_CKPT" \
    --out_dir "$out" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --lr "$LR" \
    --seed "$SEED" \
    "${extra[@]}" \
    2>&1 | tee "$out/runner.log" | tee -a "$BASE/runner_all.log"
}

# smoke first
python scripts/recon_smoke_test_r12.py 2>&1 | tee "$BASE/smoke.log" | tee -a "$SUMMARY"

run_one R12.1 r12_1
run_one R12.2 r12_2
run_one R12.3 r12_3
# R12.4-A = R12.3 weights + γ≡0 (ablation); do not retrain
run_one R12.4-A r12_4a --clone_from "$BASE/R12.3/model_best_semantic.pth"
run_one R12.4-B r12_4b

echo "" | tee -a "$SUMMARY"
echo "=== Exp-R12 DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > logs/recon_exp_r12/STATUS.txt
echo "View: bash scripts/show_recon_exp_r12_results.sh" | tee -a "$SUMMARY"
