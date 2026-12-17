#!/usr/bin/env bash
# One-shot install for SDXL generate + MindEye metrics deps.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate LVBP || true
fi

echo "=== pip install -r requirements-recon.txt ==="
pip install -r "$ROOT/requirements-recon.txt"
echo "=== verify imports ==="
python - <<'PY'
mods = [
    "diffusers", "accelerate", "safetensors",
    "skimage", "pandas", "scipy", "tqdm",
]
ok = True
for m in mods:
    try:
        __import__(m)
        print("OK", m)
    except Exception as e:
        ok = False
        print("FAIL", m, e)
try:
    import clip
    print("OK clip")
except Exception:
    try:
        import open_clip
        print("OK open_clip")
    except Exception as e:
        ok = False
        print("FAIL clip/open_clip", e)
raise SystemExit(0 if ok else 1)
PY
echo "=== ALL recon deps ready ==="
