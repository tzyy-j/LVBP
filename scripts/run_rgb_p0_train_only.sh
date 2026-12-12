#!/usr/bin/env bash
# Train only (features already extracted). Skip process_image.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5}"
mkdir -p "$ROOT/logs_freq_p0" "$ROOT/logs/main_eeg.py"

CONFIGS="rgb_gauss_lf12 rgb_disk_lf6_hf6"
SUMMARY="$ROOT/logs_freq_p0/SUMMARY_train_only.txt"
echo "=== RGB P0 TRAIN ONLY start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"

# sanity: server main_eeg.py must include new freq_config choices
python - <<'PY'
import re, pathlib
text = pathlib.Path("main_eeg.py").read_text(encoding="utf-8")
need = ["rgb_gauss_lf12", "rgb_disk_lf6_hf6"]
missing = [c for c in need if c not in text]
if missing:
    raise SystemExit("main_eeg.py outdated, missing: %s. Please overwrite from local." % missing)
print("main_eeg.py choices ok")
PY

for cfg in $CONFIGS; do
  echo "" | tee -a "$SUMMARY"
  echo "########## TRAIN $cfg $(date -Is) ##########" | tee -a "$SUMMARY"
  python main_eeg.py --freq_config "$cfg" 2>&1 | tee "$ROOT/logs_freq_p0/train_${cfg}.log"
  echo "----- metrics ($cfg) -----" | tee -a "$SUMMARY"
  grep -A 20 "All metrics (selected by validation set)" "$ROOT/logs_freq_p0/train_${cfg}.log" | tee -a "$SUMMARY" || true
done

echo "" | tee -a "$SUMMARY"
echo "=== ALL DONE $(date -Is) ===" | tee -a "$SUMMARY"
