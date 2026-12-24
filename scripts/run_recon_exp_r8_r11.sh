#!/usr/bin/env bash
# Exp-R8–R11 (+ R10-D SDXL). Feature-level first; R10-D dual IP-Adapter at end.
#
# Offline SDXL (R10-D):
#   export SDXL_TURBO_PATH=... IP_ADAPTER_PATH=... HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

FEATURE_DIR="${FEATURE_DIR:-logs/recon_cache/features}"
SPLIT="${SPLIT:-logs/recon_cache/split_manifest.json}"
SEED="${SEED:-21}"
EPOCHS="${EPOCHS:-100}"
BS="${BS:-512}"
LR="${LR:-1e-4}"
LAMBDA_NCE="${LAMBDA_NCE:-0.5}"
R45_CKPT="${R45_CKPT:-logs/recon_exp4/2026-12-17-10-23/R4.5/mlp_best_semantic.pth}"
RUN_CLIP_RAW="${RUN_CLIP_RAW:-1}"
RUN_R10D_SDXL="${RUN_R10D_SDXL:-1}"
SKIP_DONE="${SKIP_DONE:-1}"
STAMP="${STAMP:-$(date +%Y-%m-%d-%H-%M)}"
BASE="logs/recon_exp_r8_r11/${STAMP}"
mkdir -p "$BASE" logs/recon_exp_r8_r11

echo "$BASE" > logs/recon_exp_r8_r11/CURRENT.txt
echo "running" > logs/recon_exp_r8_r11/STATUS.txt
SUMMARY="$BASE/SUMMARY.txt"
echo "=== Exp-R8–R11 start $(date -Is) GPU=${CUDA_VISIBLE_DEVICES:-?} base=$BASE ===" | tee "$SUMMARY"

if [ ! -f "$FEATURE_DIR/eeg_train.pt" ]; then
  echo "ERROR: missing $FEATURE_DIR/eeg_train.pt" | tee -a "$SUMMARY"
  echo "failed" > logs/recon_exp_r8_r11/STATUS.txt
  exit 1
fi

# CLIP raw for R8.2/R8.3 MSE. Prefer existing raw/norms; else extract on CPU (avoid GPU OOM).
CLIP_DEVICE="${CLIP_DEVICE:-cpu}"
CLIP_BS="${CLIP_BS:-8}"
if [ ! -f "$FEATURE_DIR/image_clip_vit_h_raw.pt" ] && [ ! -f "$FEATURE_DIR/image_clip_vit_h_raw_norms.pt" ]; then
  if [ "${RUN_CLIP_RAW:-1}" = "0" ]; then
    echo "ERROR: no raw CLIP / norms; set RUN_CLIP_RAW=1 (CPU extract) or provide sidecar" | tee -a "$SUMMARY"
    echo "failed" > logs/recon_exp_r8_r11/STATUS.txt
    exit 1
  fi
  echo "########## CLIP raw cache on ${CLIP_DEVICE} bs=${CLIP_BS} $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "OPEN_CLIP_VIT_H=${OPEN_CLIP_VIT_H:-'(auto-search)'}" | tee -a "$SUMMARY"
  # Hide GPUs during CPU extract so OpenCLIP cannot land on a busy card
  set +e
  CUDA_VISIBLE_DEVICES= python scripts/recon_cache_clip_raw.py \
    --out_dir "$FEATURE_DIR" \
    --device "$CLIP_DEVICE" \
    --batch_size "$CLIP_BS" \
    2>&1 | tee -a "$BASE/clip_raw.log" | tee -a "$SUMMARY"
  clip_rc=${PIPESTATUS[0]}
  set -e
  if [ "$clip_rc" -ne 0 ]; then
    echo "ERROR: CLIP raw extract failed rc=$clip_rc (see $BASE/clip_raw.log). Set OPEN_CLIP_VIT_H to ViT-H safetensors." | tee -a "$SUMMARY"
    echo "failed" > logs/recon_exp_r8_r11/STATUS.txt
    exit 1
  fi
fi
if [ ! -f "$FEATURE_DIR/image_clip_vit_h_raw.pt" ] && [ ! -f "$FEATURE_DIR/image_clip_vit_h_raw_norms.pt" ]; then
  echo "ERROR: need raw CLIP or norms sidecar after extract" | tee -a "$SUMMARY"
  echo "Hint: ls logs/recon_cache/features/image_clip_vit_h* ; export OPEN_CLIP_VIT_H=/workspace/jwy/pretrained/hf_cache/models--laion--CLIP-ViT-H-14-laion2b_s32b_b79k/snapshots/main/open_clip_model.safetensors" | tee -a "$SUMMARY"
  echo "failed" > logs/recon_exp_r8_r11/STATUS.txt
  exit 1
fi

done_ck() {
  local out="$1"
  [ -f "$out/model_best_semantic.pth" ] && [ -f "$out/history.json" ] || return 1
  python - "$out" "$EPOCHS" <<'PY'
import json,sys
h=json.load(open(sys.argv[1]+"/history.json",encoding="utf-8"))
sys.exit(0 if len(h)>=int(sys.argv[2]) else 1)
PY
}

run_one() {
  local id="$1" mode="$2"
  shift 2
  local extra=("$@")
  local out="$BASE/$id"
  mkdir -p "$out"
  echo "" | tee -a "$SUMMARY"
  if [ "$SKIP_DONE" = "1" ] && done_ck "$out"; then
    echo "########## $id SKIP done $(date -Is) ##########" | tee -a "$SUMMARY"
    grep -E "cos=|DONE mode=" "$out/train.log" 2>/dev/null | tail -n 5 | tee -a "$SUMMARY" || true
    return 0
  fi
  echo "########## $id mode=$mode $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "running:$id" > logs/recon_exp_r8_r11/STATUS.txt
  python scripts/recon_train_temporal.py \
    --mode "$mode" \
    --feature_dir "$FEATURE_DIR" \
    --split_manifest "$SPLIT" \
    --group_by concept \
    --out_dir "$out" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --lr "$LR" \
    --seed "$SEED" \
    --lambda_nce "$LAMBDA_NCE" \
    ${extra[@]+"${extra[@]}"} \
    2>&1 | tee "$out/runner.log" | tee -a "$BASE/runner_all.log"
  grep -E "cos=|mse=|DONE mode=" "$out/train.log" 2>/dev/null | tail -n 8 | tee -a "$SUMMARY" || true
}

# ---- R8: losses ----
R8_INIT=()
if [ -f "$R45_CKPT" ]; then
  R8_INIT=(--init_mlp_ckpt "$R45_CKPT")
fi
run_one R8.1 r8_1 "${R8_INIT[@]}"
run_one R8.2 r8_2 "${R8_INIT[@]}"
run_one R8.3 r8_3 "${R8_INIT[@]}"

# pick best R8 loss by val_cos
BEST_LOSS="$(python - "$BASE" <<'PY'
import json,os,sys,glob,torch
base=sys.argv[1]
best,loss=None,None
for d in sorted(glob.glob(os.path.join(base,"R8.*"))):
  p=os.path.join(d,"model_best_semantic.pth")
  if not os.path.isfile(p): continue
  b=torch.load(p,map_location="cpu",weights_only=False)
  c=float(b.get("val_cos",-1))
  if best is None or c>best:
    best,loss=c,b.get("loss","cosine")
print(loss or "mse_infonce")
if best is not None:
  open(os.path.join(base,"R8_BEST_LOSS.txt"),"w").write("{}\n{}\n".format(loss,best))
PY
)"
echo "R8 winner loss=$BEST_LOSS" | tee -a "$SUMMARY"

# ---- R9–R11 with winner loss ----
run_one R9 r9 --loss "$BEST_LOSS"
run_one R10-A r10_a --loss "$BEST_LOSS"
run_one R10-B r10_b --loss "$BEST_LOSS"
run_one R10-C r10_c --loss "$BEST_LOSS"
run_one R10-D r10_d --loss "$BEST_LOSS"
run_one R11 r11 --loss "$BEST_LOSS"

# ---- R10-D SDXL dual inject ----
if [ "$RUN_R10D_SDXL" = "1" ]; then
  echo "" | tee -a "$SUMMARY"
  echo "########## R10-D SDXL dual IP-Adapter $(date -Is) ##########" | tee -a "$SUMMARY"
  CKPT="$BASE/R10-D/model_best_semantic.pth"
  if [ ! -f "$CKPT" ]; then
    echo "ERROR: missing $CKPT" | tee -a "$SUMMARY"
  else
    SDXL_OUT="${SDXL_OUT:-logs/recon_sdxl_r10d/${STAMP}}"
    mkdir -p "$SDXL_OUT"
    echo "running:R10D_SDXL" > logs/recon_exp_r8_r11/STATUS.txt
    SDXL_ARGS=(
      --ckpt "$CKPT"
      --feature_dir "$FEATURE_DIR"
      --out_dir "$SDXL_OUT"
      --subjects "${SUBJECTS:-1-10}"
      --dual_mode "${DUAL_MODE:-blend}"
      --blend "${BLEND:-0.5}"
      --seed "$SEED"
    )
    if [ -n "${SDXL_TURBO_PATH:-}" ]; then SDXL_ARGS+=(--sdxl_path "$SDXL_TURBO_PATH"); fi
    if [ -n "${IP_ADAPTER_PATH:-}" ]; then SDXL_ARGS+=(--ip_adapter_repo "$IP_ADAPTER_PATH"); fi
    if [ -n "${MAX_IMAGES:-}" ]; then SDXL_ARGS+=(--max_images "$MAX_IMAGES"); fi
    python scripts/recon_generate_r10d.py "${SDXL_ARGS[@]}" \
      2>&1 | tee "$SDXL_OUT/generate.log" | tee -a "$BASE/runner_all.log"
    OUT="$SDXL_OUT" bash scripts/run_recon_metrics_only.sh \
      2>&1 | tee -a "$SDXL_OUT/metrics.log" | tee -a "$SUMMARY" || true
    echo "R10-D SDXL out=$SDXL_OUT" | tee -a "$SUMMARY"
  fi
fi

echo "" | tee -a "$SUMMARY"
echo "=== Exp-R8–R11 DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > logs/recon_exp_r8_r11/STATUS.txt
echo "View: bash scripts/show_recon_exp_r8_r11_results.sh" | tee -a "$SUMMARY"
