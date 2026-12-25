#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "STATUS=$(cat logs/recon_exp_r14_1/STATUS.txt 2>/dev/null || echo '(none)')"
BASE="${1:-}"
if [ -z "$BASE" ]; then
  if [ -f logs/recon_exp_r14_1/CURRENT.txt ]; then
    BASE="$(cat logs/recon_exp_r14_1/CURRENT.txt)"
  else
    BASE="$(ls -dt logs/recon_exp_r14_1/20* 2>/dev/null | head -n1 || true)"
  fi
fi
echo "BASE=$BASE"
export SHOW_R14_1_BASE="$BASE"
python - <<'PY'
import json, os
base = os.environ.get("SHOW_R14_1_BASE", "")
if not base or not os.path.isdir(base):
    print("(no run)"); raise SystemExit(0)
ORDER = ["R14-1A", "R14-1B", "R14-1C"]
print("{:<10} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}".format(
    "ID", "cos", "top1", "top5", "2way", "offdiag", "self_cos"))
for name in ORDER:
    ck = os.path.join(base, name, "model_best_semantic.pth")
    sm = os.path.join(base, name, "model_smoke.pth")
    path = ck if os.path.isfile(ck) else (sm if os.path.isfile(sm) else None)
    if path is None:
        print("{:<10} {:>8}".format(name, "N"))
        continue
    import torch
    b = torch.load(path, map_location="cpu", weights_only=False)
    m = b.get("metrics") or b.get("diag") or {}
    cos = b.get("val_cos", m.get("cos_mean"))
    print("{:<10} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}".format(
        name,
        "{:.4f}".format(cos) if cos is not None else "-",
        "{:.3f}".format(m["top1"]) if m.get("top1") is not None else "-",
        "{:.3f}".format(m["top5"]) if m.get("top5") is not None else "-",
        "{:.3f}".format(m["two_way"]) if m.get("two_way") is not None else "-",
        "{:.3f}".format(m["local_offdiag_cos"]) if m.get("local_offdiag_cos") is not None else "-",
        "{:.3f}".format(m["local_self_cos"]) if m.get("local_self_cos") is not None else "-",
    ))
PY
