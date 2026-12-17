#!/usr/bin/env bash
# Stage4: prior → IP-Adapter + SDXL-Turbo (empty text prompt) → MindEye metrics.
# Default mode=r2. Set MODE=r1 for baseline.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

MODE="${MODE:-r2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOGDIR="$ROOT/logs/recon_sdxl_${MODE}"
FEATDIR="$ROOT/logs/recon_cache/features"
mkdir -p "$LOGDIR"
STAMP="$(date +%Y-%m-%d-%H-%M)"
OUT="$LOGDIR/$STAMP"
mkdir -p "$OUT"

echo "running" > "$LOGDIR/STATUS.txt"
echo "CURRENT=sdxl_${MODE}" > "$LOGDIR/STATUS.txt"
SUMMARY="$LOGDIR/SUMMARY.txt"

# optional local weights (offline-friendly)
# export SDXL_TURBO_PATH=/path/to/sdxl-turbo
# export IP_ADAPTER_PATH=/path/to/IP-Adapter

echo "=== recon SDXL mode=$MODE start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "text_prompt=ALWAYS empty (no caption into IP-Adapter)" | tee -a "$SUMMARY"
echo "out=$OUT" | tee -a "$SUMMARY"

# Fail fast on missing deps (one install command) unless SKIP_DEP_CHECK=1
if [ "${SKIP_DEP_CHECK:-0}" != "1" ]; then
  if ! python -c "import diffusers,skimage,pandas,scipy" 2>/dev/null; then
    echo "Missing recon deps — installing requirements-recon.txt ..." | tee -a "$SUMMARY"
    pip install -r "$ROOT/requirements-recon.txt" | tee -a "$SUMMARY"
  fi
fi

# find prior
PRIOR="$(ls -t "$ROOT"/logs/recon_${MODE}/*/prior_best.pth 2>/dev/null | head -n 1 || true)"
if [ -z "$PRIOR" ]; then
  echo "ERROR: no prior_best.pth under logs/recon_${MODE}/" | tee -a "$SUMMARY"
  echo "failed" > "$LOGDIR/STATUS.txt"
  exit 1
fi
echo "prior=$PRIOR" | tee -a "$SUMMARY"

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
if [ -n "${MAX_IMAGES:-}" ]; then
  SDXL_ARGS+=(--max_images "$MAX_IMAGES")
fi
if [ -n "${SDXL_TURBO_PATH:-}" ]; then
  SDXL_ARGS+=(--sdxl_path "$SDXL_TURBO_PATH")
fi
if [ -n "${IP_ADAPTER_PATH:-}" ]; then
  SDXL_ARGS+=(--ip_adapter_repo "$IP_ADAPTER_PATH")
fi
# Resume SDXL-only from a previous phase1 dir, e.g.:
#   EMBEDS_DIR=logs/recon_sdxl_r2/2026-12-16-12-39
if [ -n "${EMBEDS_DIR:-}" ]; then
  SDXL_ARGS+=(--embeds_dir "$EMBEDS_DIR")
fi

python scripts/recon_generate_sdxl.py "${SDXL_ARGS[@]}" \
  2>&1 | tee "$LOGDIR/generate_${MODE}.log" | tee -a "$OUT/generate.log"

echo "----- metrics -----" | tee -a "$SUMMARY"
python scripts/recon_eval_metrics.py \
  --recon_pt "$OUT/all_brain_recons.pt" \
  --gt_pt "$OUT/all_images.pt" \
  --out_dir "$OUT" \
  2>&1 | tee "$LOGDIR/metrics_${MODE}.log" | tee -a "$OUT/metrics_run.log"

if [ -f "$OUT/metrics.csv" ]; then
  cat "$OUT/metrics.csv" | tee -a "$SUMMARY"
fi

echo "=== SDXL $MODE DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$LOGDIR/STATUS.txt"
echo "View: MODE=$MODE bash scripts/show_recon_sdxl.sh" | tee -a "$SUMMARY"
