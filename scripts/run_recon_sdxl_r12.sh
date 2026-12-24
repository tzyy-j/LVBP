#!/usr/bin/env bash
# R12 SDXL generation for one mode. Feature ckpt from CURRENT R12 run.
#
#   MODE=r12_1 SUBJECTS=1 MAX_IMAGES=8 bash scripts/run_recon_sdxl_r12.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

MODE="${MODE:-r12_1}"
case "$MODE" in
  r12_1|R12.1) ID=R12.1 ; MODE=r12_1 ;;
  r12_2|R12.2) ID=R12.2 ; MODE=r12_2 ;;
  r12_3|R12.3) ID=R12.3 ; MODE=r12_3 ;;
  r12_4a|R12.4-A|R12.4A) ID=R12.4-A ; MODE=r12_4a ;;
  r12_4b|R12.4-B|R12.4B) ID=R12.4-B ; MODE=r12_4b ;;
  *) echo "bad MODE=$MODE"; exit 1 ;;
esac

BASE="${R12_BASE:-$(cat logs/recon_exp_r12/CURRENT.txt)}"
CKPT="$BASE/$ID/model_best_semantic.pth"
STAMP="$(basename "$BASE")"
SDXL_OUT="${SDXL_OUT:-logs/recon_sdxl_r12/${STAMP}/${ID}}"
SUBJECTS="${SUBJECTS:-1-10}"
MAX_IMAGES="${MAX_IMAGES:-0}"
SEED="${SEED:-21}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export SDXL_TURBO_PATH="${SDXL_TURBO_PATH:-/workspace/jwy/pretrained/sdxl-turbo}"
export IP_ADAPTER_PATH="${IP_ADAPTER_PATH:-/workspace/jwy/pretrained/IP-Adapter}"

if [ ! -f "$CKPT" ]; then
  echo "ERROR: missing $CKPT"
  exit 1
fi
mkdir -p "$SDXL_OUT"
echo "R12 SDXL mode=$MODE ckpt=$CKPT out=$SDXL_OUT subjects=$SUBJECTS"

EXTRA=()
if [ "${MAX_IMAGES}" != "0" ]; then
  EXTRA+=(--max_images "$MAX_IMAGES")
fi

python scripts/recon_generate_r12.py \
  --ckpt "$CKPT" \
  --feature_dir "${FEATURE_DIR:-logs/recon_cache/features}" \
  --out_dir "$SDXL_OUT" \
  --subjects "$SUBJECTS" \
  --seed "$SEED" \
  --sdxl_path "$SDXL_TURBO_PATH" \
  --ip_adapter_repo "$IP_ADAPTER_PATH" \
  "${EXTRA[@]}" \
  2>&1 | tee "$SDXL_OUT/generate.log"

if [ "${RUN_METRICS:-1}" = "1" ] && [ "${MAX_IMAGES:-0}" = "0" ]; then
  OUT="$SDXL_OUT" bash scripts/run_recon_metrics_only.sh \
    2>&1 | tee -a "$SDXL_OUT/metrics.log" || true
fi
echo "DONE $SDXL_OUT"
