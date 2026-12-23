#!/usr/bin/env bash
# R7 post-mortem: D1 norms / D2 gamma=0 / D3 R1 same-protocol (no SDXL).
#
#   R7_CKPT=logs/recon_exp_r567/2026-12-23-03-40/R7/prior_best_semantic.pth \
#   R1_CKPT=logs/recon_exp4/2026-12-17-10-23/R4.1/prior_best_semantic.pth \
#     bash scripts/run_recon_diagnose_r7.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

R7_CKPT="${R7_CKPT:-logs/recon_exp_r567/2026-12-23-03-40/R7/prior_best_semantic.pth}"
R1_CKPT="${R1_CKPT:-logs/recon_exp4/2026-12-17-10-23/R4.1/prior_best_semantic.pth}"
FEATURE_DIR="${FEATURE_DIR:-logs/recon_cache/features}"
OUT_DIR="${OUT_DIR:-logs/recon_diagnose_r7/$(date +%Y-%m-%d-%H-%M)}"
MAX_IMAGES="${MAX_IMAGES:-0}"
SKIP="${SKIP:-}"
SEED="${SEED:-42}"

mkdir -p "$OUT_DIR" logs/recon_diagnose_r7
echo "$OUT_DIR" > logs/recon_diagnose_r7/CURRENT.txt
echo "running" > logs/recon_diagnose_r7/STATUS.txt

if [ ! -f "$R7_CKPT" ]; then
  echo "ERROR: R7_CKPT missing: $R7_CKPT"
  echo "failed" > logs/recon_diagnose_r7/STATUS.txt
  exit 1
fi
if [ ! -f "$R1_CKPT" ]; then
  echo "ERROR: R1_CKPT missing: $R1_CKPT (use R4.1 prior_best_semantic.pth)"
  echo "failed" > logs/recon_diagnose_r7/STATUS.txt
  exit 1
fi

ARGS=(
  --r7_ckpt "$R7_CKPT"
  --r1_ckpt "$R1_CKPT"
  --feature_dir "$FEATURE_DIR"
  --out_dir "$OUT_DIR"
  --subjects "${SUBJECTS:-1-10}"
  --max_images "$MAX_IMAGES"
  --prior_steps "${PRIOR_STEPS:-50}"
  --prior_guidance "${PRIOR_GUIDANCE:-2.0}"
  --batch_size "${BS:-32}"
  --seed "$SEED"
)
if [ -n "$SKIP" ]; then ARGS+=(--skip "$SKIP"); fi

echo "=== R7 diagnose D1/D2/D3 start $(date -Is) GPU=${CUDA_VISIBLE_DEVICES:-?} ===" | tee "$OUT_DIR/SUMMARY.txt"
echo "R7_CKPT=$R7_CKPT" | tee -a "$OUT_DIR/SUMMARY.txt"
echo "R1_CKPT=$R1_CKPT" | tee -a "$OUT_DIR/SUMMARY.txt"
echo "OUT_DIR=$OUT_DIR MAX_IMAGES=$MAX_IMAGES SKIP=${SKIP:-none}" | tee -a "$OUT_DIR/SUMMARY.txt"

python scripts/recon_diagnose_r7.py "${ARGS[@]}" \
  2>&1 | tee "$OUT_DIR/runner.log" | tee -a logs/recon_diagnose_r7/runner_all.log

echo "done" > logs/recon_diagnose_r7/STATUS.txt
echo "View: cat $OUT_DIR/SUMMARY.txt"
echo "Full:  $OUT_DIR/report.json"
