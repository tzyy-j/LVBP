#!/usr/bin/env bash
# Exp1: multi-seed robustness (Val-selected), serial within experiment.
# 1.1 MultiBlur Static | 1.2 ⑥ Static | 1.3 ⑩ D2 λ=0.1
# Seed21 for 1.2/1.3 already done historically -> default only 42,2026 for those.
# Logs: logs/exp1/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOGDIR="$ROOT/logs/exp1"
mkdir -p "$LOGDIR" "$ROOT/logs/main_eeg.py"
SUMMARY="$LOGDIR/SUMMARY.txt"
STATUS="$LOGDIR/STATUS.txt"

echo "=== Exp1 multi-seed start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"
echo "running" > "$STATUS"

run_one() {
  local id="$1" cfg="$2" fusion="$3" lam="$4" seed="$5"
  local tag="${id}_${cfg}_${fusion}_s${seed}"
  if [ "$fusion" != "static" ]; then
    local ld_tag
    ld_tag="$(echo "$lam" | tr '.' 'p')"
    tag="${id}_${cfg}_${fusion}_ld${ld_tag}_s${seed}"
  fi
  echo "" | tee -a "$SUMMARY"
  echo "########## ${tag} $(date -Is) ##########" | tee -a "$SUMMARY"
  echo "CURRENT=${tag}" > "$STATUS"

  echo "[train] id=$id cfg=$cfg fusion=$fusion lambda=$lam seed=$seed" | tee -a "$SUMMARY"
  python main_eeg.py \
    --freq_config "$cfg" \
    --fusion_mode "$fusion" \
    --lambda_dyn "$lam" \
    --seeds "$seed" \
    2>&1 | tee "$LOGDIR/train_${tag}.log"

  echo "----- metrics ($tag) -----" | tee -a "$SUMMARY"
  grep -A 25 "All metrics (selected by validation set)" "$LOGDIR/train_${tag}.log" | tee -a "$SUMMARY" || true
}

# 1.1 original MultiBlur x12 Static — all 3 seeds
for seed in 21 42 2026; do
  run_one "1.1" "multiblur" "static" "1.0" "$seed"
done

# 1.2 ⑥ Static — seed21 done; run 42 / 2026
for seed in 42 2026; do
  run_one "1.2" "rgb_disk_lf6_hf6" "static" "1.0" "$seed"
done

# 1.3 ⑩ D2 λ=0.1 — seed21 done; run 42 / 2026
for seed in 42 2026; do
  run_one "1.3" "rgb_disk_lf6_hf6" "dyn_ctx" "0.1" "$seed"
done

echo "" | tee -a "$SUMMARY"
echo "=== Exp1 ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "done" > "$STATUS"
echo "View: bash scripts/show_exp1_results.sh" | tee -a "$SUMMARY"
