#!/usr/bin/env bash
# Exp-R5 interface (do NOT run until Exp-R4 picks a foundation config).
# Trains R5.2 mean-pool / R5.3 static / R5.4 dynamic under the chosen scale+clip_sample.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

FEATURE_DIR="${FEATURE_DIR:-logs/recon_cache/features}"
SPLIT="${SPLIT:-logs/recon_cache/split_manifest.json}"
# Required: set from Exp-R4 winner
SCALE="${SCALE:?set SCALE from Exp-R4 winner}"
CLIP_SAMPLE="${CLIP_SAMPLE:?set CLIP_SAMPLE 0/1 from Exp-R4 winner}"
SEED="${SEED:-21}"
EPOCHS="${EPOCHS:-100}"
BS="${BS:-512}"
LR="${LR:-1e-4}"
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
BASE="logs/recon_exp5/${STAMP}"
mkdir -p "$BASE"

echo "Exp-R5 scale=$SCALE clip_sample=$CLIP_SAMPLE base=$BASE"
echo "R5.1 = reuse Exp-R4 best R1 checkpoint (no retrain)"

train_mode() {
  local id="$1" mode="$2"
  local out="$BASE/$id"
  mkdir -p "$out"
  python scripts/recon_train_prior.py \
    --mode "$mode" \
    --feature_dir "$FEATURE_DIR" \
    --split_manifest "$SPLIT" \
    --group_by concept \
    --out_dir "$out" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --lr "$LR" \
    --seed "$SEED" \
    --image_embed_scale "$SCALE" \
    --clip_sample "$CLIP_SAMPLE" \
    --prediction_type epsilon \
    --semantic_every 5
}

# R5.2 mean temporal fusion
train_mode R5.2 r2_mean
# R5.3 static temporal attention
train_mode R5.3 r2_static
# R5.4 dynamic temporal attention
train_mode R5.4 r2

echo "R5.5–R5.7 are inference ablations via recon_diagnose_prior.py (gamma0 / fixed query / shuffle tokens)."
echo "DONE $BASE"
