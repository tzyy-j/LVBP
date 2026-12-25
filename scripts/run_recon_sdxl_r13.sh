#!/usr/bin/env bash
# R13 SDXL generation (Sub1 smoke by default).
#   MODE=r13_2 SUBJECTS=1 MAX_IMAGES=8 bash scripts/run_recon_sdxl_r13.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

MODE="${MODE:-r13_2}"
case "$MODE" in
  r13_2|R13.2) ID=R13.2 ; MODE=r13_2 ;;
  r13_3|R13.3) ID=R13.3 ; MODE=r13_3 ;;
  r13_4|R13.4) ID=R13.4 ; MODE=r13_4 ;;
  r13_5a|R13.5-A|R13.5A) ID=R13.5-A ; MODE=r13_5a ;;
  r13_5b|R13.5-B|R13.5B) ID=R13.5-B ; MODE=r13_5b ;;
  *) echo "unknown MODE=$MODE"; exit 1 ;;
esac

if [ -f logs/recon_exp_r13/CURRENT.txt ]; then
  BASE="$(cat logs/recon_exp_r13/CURRENT.txt)"
else
  BASE="$(ls -dt logs/recon_exp_r13/20* 2>/dev/null | head -n1 || true)"
fi
CKPT="${CKPT:-$BASE/$ID/model_best_semantic.pth}"
FEATURE_DIR="${FEATURE_DIR:-logs/r13_cache/features}"
SUBJECTS="${SUBJECTS:-1}"
MAX_IMAGES="${MAX_IMAGES:-8}"
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
OUT="logs/recon_sdxl_r13/${STAMP}/${ID}"
mkdir -p "$OUT" logs/recon_sdxl_r13

# Offline: same defaults as R12
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export SDXL_TURBO_PATH="${SDXL_TURBO_PATH:-/workspace/jwy/pretrained/sdxl-turbo}"
export IP_ADAPTER_PATH="${IP_ADAPTER_PATH:-/workspace/jwy/pretrained/IP-Adapter}"

if [ ! -f "$CKPT" ]; then
  echo "ERROR: missing ckpt $CKPT"
  exit 1
fi
if [ ! -d "$SDXL_TURBO_PATH" ]; then
  echo "ERROR: missing local SDXL at $SDXL_TURBO_PATH"
  exit 1
fi

echo "=== R13 SDXL $ID mode=$MODE sub=$SUBJECTS max=$MAX_IMAGES ==="
echo "ckpt=$CKPT"
echo "sdxl=$SDXL_TURBO_PATH ip=$IP_ADAPTER_PATH"
echo "out=$OUT"

python scripts/recon_generate_r13.py \
  --ckpt "$CKPT" \
  --feature_dir "$FEATURE_DIR" \
  --out_dir "$OUT" \
  --subjects "$SUBJECTS" \
  --max_images "$MAX_IMAGES" \
  --sdxl_path "$SDXL_TURBO_PATH" \
  --ip_adapter_repo "$IP_ADAPTER_PATH" \
  2>&1 | tee "$OUT/generate_runner.log"

echo "DONE $OUT"
# optional metrics if same script as R12 exists
if [ -f scripts/recon_eval_sdxl_metrics.py ]; then
  python scripts/recon_eval_sdxl_metrics.py --out_dir "$OUT" 2>&1 | tee -a "$OUT/generate_runner.log" || true
fi
