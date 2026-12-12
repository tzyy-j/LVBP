#!/usr/bin/env bash
# Exp7 only: Y-channel + 12 Gaussian spectral lowpass.
# Isolated from exp5/6 (does not touch their runner / feature tags).
# Logs: logs/main_eeg.py/y_gauss_lf12/<timestamp>/  + logs_freq_exp7/
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
mkdir -p "$ROOT/logs_freq_exp7" "$ROOT/logs/main_eeg.py"

CFG="y_gauss_lf12"
SUMMARY="$ROOT/logs_freq_exp7/SUMMARY.txt"
echo "=== Exp7 $CFG start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES ===" | tee "$SUMMARY"

# fail fast if main_eeg.py not updated
python - <<'PY'
import pathlib
text = pathlib.Path("main_eeg.py").read_text(encoding="utf-8")
if "y_gauss_lf12" not in text:
    raise SystemExit("main_eeg.py missing y_gauss_lf12; overwrite from local first.")
print("main_eeg.py ok")
PY

echo "[1/2] extract: $CFG" | tee -a "$SUMMARY"
python preprocess/process_image.py --config "$CFG" --force 2>&1 | tee "$ROOT/logs_freq_exp7/extract_${CFG}.log"

echo "[2/2] train: $CFG -> logs/main_eeg.py/${CFG}/..." | tee -a "$SUMMARY"
python main_eeg.py --freq_config "$CFG" 2>&1 | tee "$ROOT/logs_freq_exp7/train_${CFG}.log"

echo "----- metrics ($CFG) -----" | tee -a "$SUMMARY"
grep -A 20 "All metrics (selected by validation set)" "$ROOT/logs_freq_exp7/train_${CFG}.log" | tee -a "$SUMMARY" || true

echo "=== Exp7 DONE $(date -Is) ===" | tee -a "$SUMMARY"
echo "View: bash scripts/show_exp7_results.sh" | tee -a "$SUMMARY"
