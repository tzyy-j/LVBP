#!/usr/bin/env bash
# Exp-R4: foundation prior repair (feature-level ONLY; no SDXL).
# Serial: R4.1 → R4.2 → R4.3 → R4.4 → R4.5 under logs/recon_exp4/<stamp>/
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
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
BASE="logs/recon_exp4/${STAMP}"
mkdir -p "$BASE" logs/recon_exp4

# Point "latest" helpers at this run
echo "$BASE" > logs/recon_exp4/CURRENT.txt
echo "running" > logs/recon_exp4/STATUS.txt
SUMMARY="$BASE/SUMMARY.txt"
echo "=== Exp-R4 start $(date -Is) GPU=${CUDA_VISIBLE_DEVICES:-?} base=$BASE ===" | tee "$SUMMARY"
echo "feature_dir=$FEATURE_DIR split=$SPLIT seed=$SEED epochs=$EPOCHS" | tee -a "$SUMMARY"

if [ ! -f "$FEATURE_DIR/eeg_train.pt" ] || [ ! -f "$FEATURE_DIR/image_clip_vit_h.pt" ]; then
  echo "ERROR: missing feature cache under $FEATURE_DIR" | tee -a "$SUMMARY"
  echo "failed" > logs/recon_exp4/STATUS.txt
  exit 1
fi

run_r1() {
  local id="$1" scale="$2" clip="$3"
  local out="$BASE/$id"
  mkdir -p "$out"
  echo "" | tee -a "$SUMMARY"
  echo "########## $id scale=$scale clip_sample=$clip $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "running:$id" > logs/recon_exp4/STATUS.txt
  python scripts/recon_train_prior.py \
    --mode r1 \
    --feature_dir "$FEATURE_DIR" \
    --split_manifest "$SPLIT" \
    --group_by concept \
    --out_dir "$out" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --lr "$LR" \
    --seed "$SEED" \
    --image_embed_scale "$scale" \
    --clip_sample "$clip" \
    --prediction_type epsilon \
    --semantic_every 5 \
    2>&1 | tee "$out/runner.log" | tee -a "$BASE/runner_all.log"
  # append last semantic lines into SUMMARY
  grep -E "val_cos=|BEST val_|saved prior_best_semantic" "$out/train.log" 2>/dev/null | tail -n 8 | tee -a "$SUMMARY" || true
}

run_r1 R4.1 1 1
run_r1 R4.2 1 0
run_r1 R4.3 8 0
run_r1 R4.4 32 0

echo "" | tee -a "$SUMMARY"
echo "########## R4.5 MLP $(date -Is) ##########" | tee -a "$SUMMARY"
echo "running:R4.5" > logs/recon_exp4/STATUS.txt
mkdir -p "$BASE/R4.5"
python scripts/recon_train_mlp.py \
  --feature_dir "$FEATURE_DIR" \
  --split_manifest "$SPLIT" \
  --group_by concept \
  --out_dir "$BASE/R4.5" \
  --epochs "$EPOCHS" \
  --batch_size "$BS" \
  --lr "$LR" \
  --seed "$SEED" \
  2>&1 | tee "$BASE/R4.5/runner.log" | tee -a "$BASE/runner_all.log"
grep -E "val_cos=|saved mlp_best|DONE best_cos" "$BASE/R4.5/train.log" 2>/dev/null | tail -n 8 | tee -a "$SUMMARY" || true

echo "" | tee -a "$SUMMARY"
echo "=== Exp-R4 training DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > logs/recon_exp4/STATUS.txt
echo "View anytime: bash scripts/show_recon_exp4_results.sh" | tee -a "$SUMMARY"
echo "SDXL ONLY after picking winner (not part of this script)." | tee -a "$SUMMARY"
