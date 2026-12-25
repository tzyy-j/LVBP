#!/usr/bin/env bash
# Recompute R14-0 E3 with true D2-fused RN50 targets.
# Writes under logs/r14_0/<stamp>_e3_fused/ — does not overwrite prior R14-0 or R13.
#
#   CUDA_VISIBLE_DEVICES=3 bash scripts/run_r14_0_fix_e3.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
SUBJECT="${SUBJECT:-1}"
TARGET_PT="${TARGET_PT:-logs/r14_cache/image_fused_rn50.pt}"
CKPT_ROOT="${CKPT_ROOT:-}"
if [ -z "$CKPT_ROOT" ] && [ -f logs/recon_prep/ckpt_root.txt ]; then
  CKPT_ROOT="$(cat logs/recon_prep/ckpt_root.txt)"
fi
if [ -z "$CKPT_ROOT" ]; then
  CKPT_ROOT="$(ls -dt logs/main_eeg.py/rgb_disk_lf10_hf6_dyn_ctx_ld1p0_eeg_win6_uneq_conv_k10_s21/*/ 2>/dev/null | head -n1 || true)"
fi
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
OUT="logs/r14_0/${STAMP}_sub$(printf '%02d' "$SUBJECT")_e3_fused"
mkdir -p "$OUT" logs/r14_cache logs/r14_0

if [ ! -f "$TARGET_PT" ]; then
  echo "caching fused RN50..."
  python scripts/r14_cache_fused_rn50.py \
    --ckpt_root "$CKPT_ROOT" \
    --out_pt "$TARGET_PT" \
    2>&1 | tee "$OUT/cache_fused.log"
fi

python scripts/r14_0_fix_e3.py \
  --ckpt_root "$CKPT_ROOT" \
  --subject "$SUBJECT" \
  --fused_pt "$TARGET_PT" \
  --out_dir "$OUT" \
  2>&1 | tee "$OUT/runner.log"

echo "DONE $OUT"
echo "csv: $OUT/window_ablation_fused.csv"
