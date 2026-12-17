#!/usr/bin/env bash
# Exp-R4: foundation prior repair (feature-level only; no full SDXL by default).
# R4.1–R4.4 diffusion priors + R4.5 MLP. All share the same split_manifest.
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
mkdir -p "$BASE"

echo "=== Exp-R4 base=$BASE feature_dir=$FEATURE_DIR ==="

run_r1() {
  local id="$1" scale="$2" clip="$3"
  local out="$BASE/$id"
  mkdir -p "$out"
  echo ">>> $id scale=$scale clip_sample=$clip"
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
    --semantic_every 5
}

# R4.1 R1 scale=1 clip=True
run_r1 R4.1 1 1
# R4.2 R1 scale=1 clip=False
run_r1 R4.2 1 0
# R4.3 R1 scale=8 clip=False
run_r1 R4.3 8 0
# R4.4 R1 scale=32 clip=False
run_r1 R4.4 32 0

# R4.5 MLP baseline
echo ">>> R4.5 MLP"
python scripts/recon_train_mlp.py \
  --feature_dir "$FEATURE_DIR" \
  --split_manifest "$SPLIT" \
  --group_by concept \
  --out_dir "$BASE/R4.5" \
  --epochs "$EPOCHS" \
  --batch_size "$BS" \
  --lr "$LR" \
  --seed "$SEED"

echo "=== Exp-R4 training DONE ==="
echo "Summarize: bash scripts/show_recon_exp4_results.sh $BASE"
echo "NOTE: SDXL full recon is NOT run here. Pick best by val_cos, then generate."
