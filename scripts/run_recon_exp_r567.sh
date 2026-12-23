#!/usr/bin/env bash
# Exp-R5 / R6 / R7 — spatiotemporal follow-ups with R4.5 MLP as baseline.
#
#   R5  mlp_st     : (Z_E, F_E) → ST encode → residual → MLP   [feature-level]
#   R6  mlp_static : learnable window weights (no t) → MLP     [feature-level]
#   R7  r2         : dynamic TemporalAttention(t, F_E) prior   [diffusion prior]
#
# Same split_manifest / seed / epochs / LR as R4.5. No SDXL here — pick by val_cos
# then: PRIOR_CKPT=... MODE=mlp_st|mlp_static|r2 bash scripts/run_recon_sdxl.sh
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
# R4.5 MLP head — required for fair R5/R6 init (γ=0 == R4.5 output)
R45_CKPT="${R45_CKPT:-logs/recon_exp4/2026-12-17-10-23/R4.5/mlp_best_semantic.pth}"
# R7 prior scale/clip: R4 showed scale≠1 did not rescue prior; keep R4.1 defaults
R7_SCALE="${R7_SCALE:-1}"
R7_CLIP_SAMPLE="${R7_CLIP_SAMPLE:-1}"
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
BASE="logs/recon_exp_r567/${STAMP}"
mkdir -p "$BASE" logs/recon_exp_r567

echo "$BASE" > logs/recon_exp_r567/CURRENT.txt
echo "running" > logs/recon_exp_r567/STATUS.txt
SUMMARY="$BASE/SUMMARY.txt"
echo "=== Exp-R5/R6/R7 start $(date -Is) GPU=${CUDA_VISIBLE_DEVICES:-?} base=$BASE ===" | tee "$SUMMARY"
echo "feature_dir=$FEATURE_DIR split=$SPLIT seed=$SEED epochs=$EPOCHS" | tee -a "$SUMMARY"
echo "R45_CKPT=$R45_CKPT (MLP head init for R5/R6)" | tee -a "$SUMMARY"
echo "R4.5 baseline reference: mlp val_cos≈0.643 (fixed; not retrained here)" | tee -a "$SUMMARY"

if [ ! -f "$FEATURE_DIR/eeg_train.pt" ] || [ ! -f "$FEATURE_DIR/image_clip_vit_h.pt" ]; then
  echo "ERROR: missing feature cache under $FEATURE_DIR" | tee -a "$SUMMARY"
  echo "failed" > logs/recon_exp_r567/STATUS.txt
  exit 1
fi
if [ ! -f "$R45_CKPT" ]; then
  echo "ERROR: R4.5 MLP ckpt missing: $R45_CKPT" | tee -a "$SUMMARY"
  echo "Set R45_CKPT=/path/to/mlp_best_semantic.pth" | tee -a "$SUMMARY"
  echo "failed" > logs/recon_exp_r567/STATUS.txt
  exit 1
fi

mlp_done() {
  local out="$1"
  [ -f "$out/mlp_best_semantic.pth" ] || return 1
  [ -f "$out/history.json" ] || return 1
  python - "$out" "$EPOCHS" <<'PY'
import json, sys
hist = json.load(open(sys.argv[1] + "/history.json", encoding="utf-8"))
need = int(sys.argv[2])
sys.exit(0 if len(hist) >= need else 1)
PY
}

prior_done() {
  local out="$1"
  [ -f "$out/prior_best_semantic.pth" ] || return 1
  [ -f "$out/history.json" ] || return 1
  python - "$out" "$EPOCHS" <<'PY'
import json, sys
hist = json.load(open(sys.argv[1] + "/history.json", encoding="utf-8"))
need = int(sys.argv[2])
sys.exit(0 if len(hist) >= need else 1)
PY
}

mark_mlp_done_log() {
  # Repair older runs that crashed on the DONE log line after finishing epochs.
  local out="$1" mode="$2"
  if [ -f "$out/train.log" ] && ! grep -q "DONE mode=" "$out/train.log" 2>/dev/null; then
    local cos
    cos="$(python - "$out" <<'PY'
import torch, sys
b=torch.load(sys.argv[1]+"/mlp_best_semantic.pth", map_location="cpu", weights_only=False)
print("{:.4f}".format(float(b.get("val_cos", 0.0))))
PY
)"
    echo "DONE mode=${mode} best_cos=${cos} -> ${out}" >> "$out/train.log"
  fi
}

run_mlp() {
  local id="$1" mode="$2"
  local out="$BASE/$id"
  mkdir -p "$out"
  echo "" | tee -a "$SUMMARY"
  if [ "${SKIP_DONE:-1}" = "1" ] && mlp_done "$out"; then
    mark_mlp_done_log "$out" "$mode"
    echo "########## $id SKIP (already done) $(date -Is) ##########" | tee -a "$SUMMARY"
    grep -E "val_cos=|saved mlp_best|DONE mode=" "$out/train.log" 2>/dev/null | tail -n 6 | tee -a "$SUMMARY" || true
    return 0
  fi
  echo "########## $id mode=$mode init_mlp=$R45_CKPT $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "running:$id" > logs/recon_exp_r567/STATUS.txt
  python scripts/recon_train_mlp.py \
    --mode "$mode" \
    --feature_dir "$FEATURE_DIR" \
    --split_manifest "$SPLIT" \
    --group_by concept \
    --out_dir "$out" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --lr "$LR" \
    --seed "$SEED" \
    --init_mlp_ckpt "$R45_CKPT" \
    2>&1 | tee "$out/runner.log" | tee -a "$BASE/runner_all.log"
  grep -E "val_cos=|saved mlp_best|DONE mode=|verified γ" "$out/train.log" 2>/dev/null | tail -n 10 | tee -a "$SUMMARY" || true
}

# R5: spatiotemporal MLP
run_mlp R5 mlp_st
# R6: static window fusion MLP
run_mlp R6 mlp_static

# R7: dynamic temporal prior (diffusion)
echo "" | tee -a "$SUMMARY"
if [ "${SKIP_DONE:-1}" = "1" ] && prior_done "$BASE/R7"; then
  echo "########## R7 SKIP (already done) $(date -Is) ##########" | tee -a "$SUMMARY"
else
  echo "########## R7 mode=r2 (dynamic prior) scale=$R7_SCALE clip_sample=$R7_CLIP_SAMPLE $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "running:R7" > logs/recon_exp_r567/STATUS.txt
  mkdir -p "$BASE/R7"
  python scripts/recon_train_prior.py \
    --mode r2 \
    --feature_dir "$FEATURE_DIR" \
    --split_manifest "$SPLIT" \
    --group_by concept \
    --out_dir "$BASE/R7" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --lr "$LR" \
    --seed "$SEED" \
    --image_embed_scale "$R7_SCALE" \
    --clip_sample "$R7_CLIP_SAMPLE" \
    --prediction_type epsilon \
    --semantic_every 5 \
    2>&1 | tee "$BASE/R7/runner.log" | tee -a "$BASE/runner_all.log"
  grep -E "val_cos=|BEST val_|saved prior_best_semantic" "$BASE/R7/train.log" 2>/dev/null | tail -n 8 | tee -a "$SUMMARY" || true
fi

echo "" | tee -a "$SUMMARY"
echo "=== Exp-R5/R6/R7 training DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > logs/recon_exp_r567/STATUS.txt
echo "View: bash scripts/show_recon_exp_r567_results.sh" | tee -a "$SUMMARY"
echo "Compare val_cos to R4.5 (~0.643). SDXL only after pick:" | tee -a "$SUMMARY"
echo "  PRIOR_CKPT=$BASE/R5/mlp_best_semantic.pth MODE=mlp_st bash scripts/run_recon_sdxl.sh" | tee -a "$SUMMARY"
echo "  PRIOR_CKPT=$BASE/R6/mlp_best_semantic.pth MODE=mlp_static bash scripts/run_recon_sdxl.sh" | tee -a "$SUMMARY"
echo "  PRIOR_CKPT=$BASE/R7/prior_best_semantic.pth MODE=r2 bash scripts/run_recon_sdxl.sh" | tee -a "$SUMMARY"
