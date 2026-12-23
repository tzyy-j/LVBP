#!/usr/bin/env bash
# Stage4: prior → IP-Adapter + SDXL-Turbo (empty text) → per-subject MindEye metrics.
#
# ALWAYS pass an explicit checkpoint (prefer *_best_semantic.pth).
#   PRIOR_CKPT=logs/recon_exp4/<ts>/R4.5/mlp_best_semantic.pth MODE=mlp \
#     bash scripts/run_recon_sdxl.sh
#   PRIOR_CKPT=logs/recon_exp_r567/<ts>/R5/mlp_best_semantic.pth MODE=mlp_st \
#     bash scripts/run_recon_sdxl.sh
#
# Legacy auto-pick of logs/recon_${MODE}/*/prior_best.pth is DISABLED by default
# (set ALLOW_LEGACY_PRIOR=1 to re-enable for old R1/R2 only).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

MODE="${MODE:-r1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOGDIR="$ROOT/logs/recon_sdxl_${MODE}"
FEATDIR="${FEATURE_DIR:-$ROOT/logs/recon_cache/features}"
mkdir -p "$LOGDIR"
STAMP="$(date +%Y-%m-%d-%H-%M)"
OUT="${OUT_DIR:-$LOGDIR/$STAMP}"
mkdir -p "$OUT"

echo "running" > "$LOGDIR/STATUS.txt"
SUMMARY="$LOGDIR/SUMMARY.txt"

echo "=== recon SDXL mode=$MODE start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "text_prompt=ALWAYS empty" | tee -a "$SUMMARY"
echo "out=$OUT" | tee -a "$SUMMARY"

if [ "${SKIP_DEP_CHECK:-0}" != "1" ]; then
  if ! python -c "import diffusers,skimage,pandas,scipy" 2>/dev/null; then
    echo "Missing recon deps — installing requirements-recon.txt ..." | tee -a "$SUMMARY"
    pip install -r "$ROOT/requirements-recon.txt" | tee -a "$SUMMARY"
  fi
fi

PRIOR="${PRIOR_CKPT:-}"
if [ -z "$PRIOR" ]; then
  if [ "${ALLOW_LEGACY_PRIOR:-0}" = "1" ]; then
    PRIOR="$(ls -t "$ROOT"/logs/recon_${MODE}/*/prior_best_semantic.pth \
                  "$ROOT"/logs/recon_${MODE}/*/prior_best.pth 2>/dev/null | head -n 1 || true)"
    echo "WARNING: ALLOW_LEGACY_PRIOR=1 auto-selected $PRIOR" | tee -a "$SUMMARY"
  else
    echo "ERROR: set PRIOR_CKPT=.../prior_best_semantic.pth (Exp-R4/R5 require explicit ckpt)." | tee -a "$SUMMARY"
    echo "Example:" | tee -a "$SUMMARY"
    echo "  PRIOR_CKPT=logs/recon_exp4/<ts>/R4.4/prior_best_semantic.pth bash scripts/run_recon_sdxl.sh" | tee -a "$SUMMARY"
    echo "failed" > "$LOGDIR/STATUS.txt"
    exit 1
  fi
fi
if [ ! -f "$PRIOR" ]; then
  echo "ERROR: PRIOR_CKPT not found: $PRIOR" | tee -a "$SUMMARY"
  echo "failed" > "$LOGDIR/STATUS.txt"
  exit 1
fi
echo "prior=$PRIOR" | tee -a "$SUMMARY"

# Record sampling config for audit
python - <<PY | tee -a "$SUMMARY"
import torch, json
p=r"""$PRIOR"""
b=torch.load(p, map_location="cpu", weights_only=False)
keys=["mode","image_embed_scale","clip_sample","prediction_type","epoch","val_cos","val_mse","seed","num_train_timesteps"]
print("checkpoint_meta:", {k:b.get(k) for k in keys if k in b or k in ("mode",)})
PY

SDXL_ARGS=(
  --mode "$MODE"
  --prior_ckpt "$PRIOR"
  --feature_dir "$FEATDIR"
  --out_dir "$OUT"
  --subjects "${SUBJECTS:-1-10}"
  --pool "${POOL:-per_subject}"
  --prior_steps "${PRIOR_STEPS:-50}"
  --prior_guidance "${PRIOR_GUIDANCE:-2.0}"
  --sdxl_steps "${SDXL_STEPS:-4}"
  --seed "${SEED:-42}"
)
if [ -n "${MAX_IMAGES:-}" ]; then SDXL_ARGS+=(--max_images "$MAX_IMAGES"); fi
if [ -n "${SDXL_TURBO_PATH:-}" ]; then SDXL_ARGS+=(--sdxl_path "$SDXL_TURBO_PATH"); fi
if [ -n "${IP_ADAPTER_PATH:-}" ]; then SDXL_ARGS+=(--ip_adapter_repo "$IP_ADAPTER_PATH"); fi
if [ -n "${EMBEDS_DIR:-}" ]; then SDXL_ARGS+=(--embeds_dir "$EMBEDS_DIR"); fi
if [ "${USE_GT_CLIP:-0}" = "1" ]; then SDXL_ARGS+=(--use_gt_clip); fi

echo "SDXL_ARGS=${SDXL_ARGS[*]}" | tee -a "$SUMMARY"

python scripts/recon_generate_sdxl.py "${SDXL_ARGS[@]}" \
  2>&1 | tee "$LOGDIR/generate_${MODE}.log" | tee -a "$OUT/generate.log"

echo "----- metrics (per-subject) -----" | tee -a "$SUMMARY"
OUT="$OUT" bash scripts/run_recon_metrics_only.sh 2>&1 | tee -a "$SUMMARY"

if [ -f "$OUT/metrics_summary.csv" ]; then
  cat "$OUT/metrics_summary.csv" | tee -a "$SUMMARY"
elif [ -f "$OUT/metrics.csv" ]; then
  cat "$OUT/metrics.csv" | tee -a "$SUMMARY"
fi

echo "=== SDXL $MODE DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$LOGDIR/STATUS.txt"
