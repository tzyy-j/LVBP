#!/usr/bin/env bash
# Re-run MindEye metrics on an existing SDXL output dir (no re-generate).
# Usage: OUT=logs/recon_sdxl_r2/2026-12-17-01-48 bash scripts/run_recon_metrics_only.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

OUT="${OUT:-}"
if [ -z "$OUT" ]; then
  OUT="$(ls -td "$ROOT"/logs/recon_sdxl_r2/*/ 2>/dev/null | head -n 1 || true)"
  OUT="${OUT%/}"
fi
if [ -z "$OUT" ] || [ ! -f "$OUT/all_brain_recons.pt" ]; then
  echo "ERROR: set OUT=logs/recon_sdxl_r2/<timestamp> (need all_brain_recons.pt)"
  exit 1
fi

if ! python -c "import skimage,pandas,scipy" 2>/dev/null; then
  echo "Installing requirements-recon.txt ..."
  pip install -r "$ROOT/requirements-recon.txt"
fi

echo "metrics on $OUT"
# Prefer a free GPU; pixel metrics are CPU; nets use small batches
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
python scripts/recon_eval_metrics.py \
  --recon_pt "$OUT/all_brain_recons.pt" \
  --gt_pt "$OUT/all_images.pt" \
  --out_dir "$OUT" \
  --batch_size "${BATCH_SIZE:-32}"
echo "View: cat $OUT/metrics.csv"
