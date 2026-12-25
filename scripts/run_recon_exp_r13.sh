#!/usr/bin/env bash
# R13.2–R13.5 feature-level training (CLIP-aligned EEG → IP cond). No SDXL.
# Prerequisite: logs/r13_cache/features from r13_merge_export_features.py
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

FEATURE_DIR="${FEATURE_DIR:-logs/r13_cache/features}"
SPLIT="${SPLIT:-logs/r13_cache/split_manifest.json}"
SEED="${SEED:-21}"
EPOCHS="${EPOCHS:-100}"
BS="${BS:-512}"
LR="${LR:-1e-4}"
SKIP_DONE="${SKIP_DONE:-1}"
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
BASE="logs/recon_exp_r13/${STAMP}"
mkdir -p "$BASE" logs/recon_exp_r13

echo "$BASE" > logs/recon_exp_r13/CURRENT.txt
echo "running" > logs/recon_exp_r13/STATUS.txt
SUMMARY="$BASE/SUMMARY.txt"
echo "=== Exp-R13.2–5 start $(date -Is) GPU=${CUDA_VISIBLE_DEVICES:-?} base=$BASE ===" | tee "$SUMMARY"
echo "feature_dir=$FEATURE_DIR" | tee -a "$SUMMARY"

if [ ! -f "$FEATURE_DIR/eeg_train.pt" ]; then
  echo "ERROR: missing $FEATURE_DIR/eeg_train.pt — export first" | tee -a "$SUMMARY"
  echo "failed" > logs/recon_exp_r13/STATUS.txt
  exit 1
fi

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
  echo "running:$id" > logs/recon_exp_r13/STATUS.txt
  python scripts/recon_train_r13.py \
    --mode "$mode" \
    --feature_dir "$FEATURE_DIR" \
    --split_manifest "$SPLIT" \
    --out_dir "$out" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --lr "$LR" \
    --seed "$SEED" \
    "${extra[@]}" \
    2>&1 | tee "$out/runner.log" | tee -a "$BASE/runner_all.log"
}

run_one R13.2 r13_2
run_one R13.3 r13_3 --global_ckpt "$BASE/R13.2/model_best_semantic.pth"
run_one R13.4 r13_4 --global_ckpt "$BASE/R13.2/model_best_semantic.pth"
run_one R13.5-A r13_5a --clone_from "$BASE/R13.4/model_best_semantic.pth"
run_one R13.5-B r13_5b --global_ckpt "$BASE/R13.2/model_best_semantic.pth"

echo "" | tee -a "$SUMMARY"
echo "=== Exp-R13.2–5 DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > logs/recon_exp_r13/STATUS.txt
echo "View: bash scripts/show_recon_exp_r13_results.sh" | tee -a "$SUMMARY"
echo "SDXL smoke: MODE=r13_2 SUBJECTS=1 MAX_IMAGES=8 bash scripts/run_recon_sdxl_r13.sh" | tee -a "$SUMMARY"
