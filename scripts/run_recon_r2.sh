#!/usr/bin/env bash
# Stage3-R2: diffusion prior + temporal attention (Z_E + gamma Z_T)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
LOGDIR="$ROOT/logs/recon_r2"
FEATDIR="$ROOT/logs/recon_cache/features"
mkdir -p "$LOGDIR"
echo "CURRENT=r2_prior" > "$LOGDIR/STATUS.txt"

echo "=== R2 prior start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$LOGDIR/SUMMARY.txt"
python scripts/recon_train_prior.py \
  --mode r2 \
  --feature_dir "$FEATDIR" \
  --out_dir "$LOGDIR/$(date +%Y-%m-%d-%H-%M)" \
  --epochs "${RECON_EPOCHS:-100}" \
  2>&1 | tee "$LOGDIR/train_r2.log"

echo "=== R2 DONE $(date -Is) ===" | tee -a "$LOGDIR/SUMMARY.txt"
echo "done" > "$LOGDIR/STATUS.txt"
echo "View: bash scripts/show_recon_r2_results.sh" | tee -a "$LOGDIR/SUMMARY.txt"
