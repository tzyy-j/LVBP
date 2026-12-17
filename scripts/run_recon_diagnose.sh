#!/usr/bin/env bash
# Feature-level R3.1–R3.5 (no SDXL). Optional R3.6 with RUN_SDXL=1.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

R1_CKPT="${R1_CKPT:-}"
R2_CKPT="${R2_CKPT:-}"
FEATURE_DIR="${FEATURE_DIR:-logs/recon_cache/features}"
OUT_DIR="${OUT_DIR:-logs/recon_diagnose/$(date +%Y-%m-%d-%H-%M)}"
MAX_IMAGES="${MAX_IMAGES:-0}"
RUN_SDXL="${RUN_SDXL:-0}"
R36_MAX="${R36_MAX:-50}"
# comma list, e.g. SKIP=r31,r36  (R3.1 already done; R3.6 via separate SDXL run)
SKIP="${SKIP:-}"

ARGS=(
  --feature_dir "$FEATURE_DIR"
  --out_dir "$OUT_DIR"
  --subjects 1-10
  --max_images "$MAX_IMAGES"
  --prior_steps 50
  --prior_guidance 2.0
  --batch_size 32
  --seed 42
)
if [ -n "$R1_CKPT" ]; then ARGS+=(--r1_ckpt "$R1_CKPT"); fi
if [ -n "$R2_CKPT" ]; then ARGS+=(--r2_ckpt "$R2_CKPT"); fi
if [ -n "$SKIP" ]; then ARGS+=(--skip "$SKIP"); fi
if [ "$RUN_SDXL" = "1" ]; then
  ARGS+=(--run_sdxl --r36_max "$R36_MAX")
fi

echo "OUT_DIR=$OUT_DIR SKIP=${SKIP:-none}"
python scripts/recon_diagnose_prior.py "${ARGS[@]}"
echo "report: $OUT_DIR/report.json"
