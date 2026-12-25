#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "STATUS=$(cat logs/recon_exp_r14_a/STATUS.txt 2>/dev/null || echo '(none)')"
BASE="${1:-}"
if [ -z "$BASE" ]; then
  if [ -f logs/recon_exp_r14_a/CURRENT.txt ]; then
    BASE="$(cat logs/recon_exp_r14_a/CURRENT.txt)"
  else
    BASE="$(ls -dt logs/recon_exp_r14_a/20* 2>/dev/null | head -n1 || true)"
  fi
fi
echo "BASE=$BASE"
export SHOW_R14_A_BASE="$BASE"
python - <<'PY'
import json, os
base = os.environ.get("SHOW_R14_A_BASE", "")
if not base or not os.path.isdir(base):
    print("(no run)"); raise SystemExit(0)
path = os.path.join(base, "R14-A-G", "model_best_semantic.pth")
sm = os.path.join(base, "R14-A-G", "model_smoke.pth")
ck = path if os.path.isfile(path) else (sm if os.path.isfile(sm) else None)
if ck is None:
    print("R14-A-G  N/A"); raise SystemExit(0)
import torch
b = torch.load(ck, map_location="cpu", weights_only=False)
m = b.get("metrics") or {}
print("{:<10} cos={} top1={} top5={} 2way={} ft_offdiag={} params={}".format(
    "R14-A-G",
    "{:.4f}".format(b.get("val_cos", m.get("cos_mean") or -1)),
    "{:.3f}".format(m["top1"]) if m.get("top1") is not None else "-",
    "{:.3f}".format(m["top5"]) if m.get("top5") is not None else "-",
    "{:.3f}".format(m["two_way"]) if m.get("two_way") is not None else "-",
    "{:.3f}".format(m["ft_offdiag_cos"]) if m.get("ft_offdiag_cos") is not None else "-",
    b.get("n_params"),
))
PY
