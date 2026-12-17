#!/usr/bin/env bash
# Re-run MindEye metrics on an existing SDXL output dir (no re-generate).
# Prefers per-subject protocol (images/sub-XX/). Falls back to flat tensors.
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
if [ -z "$OUT" ]; then
  echo "ERROR: set OUT=logs/recon_sdxl_<mode>/<timestamp>"
  exit 1
fi

if ! python -c "import skimage,pandas,scipy" 2>/dev/null; then
  echo "Installing requirements-recon.txt ..."
  pip install -r "$ROOT/requirements-recon.txt"
fi

echo "metrics on $OUT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

if [ -d "$OUT/images" ]; then
  python scripts/recon_eval_metrics.py \
    --recon_dir "$OUT" \
    --out_dir "$OUT" \
    --batch_size "${BATCH_SIZE:-32}"
elif [ -f "$OUT/all_brain_recons.pt" ]; then
  EXTRA=()
  if [ -f "$OUT/subjects.json" ]; then
    EXTRA+=(--subjects_json "$OUT/subjects.json")
  fi
  if [ -f "$OUT/keys.json" ]; then
    EXTRA+=(--keys_json "$OUT/keys.json")
  fi
  python scripts/recon_eval_metrics.py \
    --recon_pt "$OUT/all_brain_recons.pt" \
    --gt_pt "$OUT/all_images.pt" \
    --out_dir "$OUT" \
    --batch_size "${BATCH_SIZE:-32}" \
    "${EXTRA[@]}"
else
  echo "ERROR: need images/sub-XX/ or all_brain_recons.pt in $OUT"
  exit 1
fi
echo "View: cat $OUT/metrics_summary.csv"
