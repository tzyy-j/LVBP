#!/usr/bin/env bash
# Show Exp-R13.2–5 feature-level results.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "STATUS=$(cat logs/recon_exp_r13/STATUS.txt 2>/dev/null || echo '(none)')"
BASE="${1:-}"
if [ -z "$BASE" ]; then
  if [ -f logs/recon_exp_r13/CURRENT.txt ]; then
    BASE="$(cat logs/recon_exp_r13/CURRENT.txt)"
  else
    shopt -s nullglob
    cands=("$ROOT"/logs/recon_exp_r13/20*)
    shopt -u nullglob
    if [ ${#cands[@]} -eq 0 ]; then echo "(no runs)"; exit 0; fi
    BASE="$(ls -dt "${cands[@]}" | head -n 1)"
  fi
fi
echo "BASE=$BASE"
echo ""
if [ -f "$BASE/SUMMARY.txt" ]; then
  echo "----- SUMMARY (tail) -----"
  tail -n 40 "$BASE/SUMMARY.txt" || true
  echo ""
fi

export SHOW_R13_BASE="$BASE"
python - <<'PY'
import json, os
base = os.environ["SHOW_R13_BASE"]
ORDER = ["R13.2", "R13.3", "R13.4", "R13.5-A", "R13.5-B"]
print("{:<10} {:<8} {:>8} {:>8} {:>6} {:>6} {:>6} {:>10} {:>5}".format(
    "ID", "mode", "cos", "mse", "2way", "top1", "top5", "params", "ckpt"))
rows = []
for name in ORDER:
    d = os.path.join(base, name)
    ck = os.path.join(d, "model_best_semantic.pth")
    if not os.path.isfile(ck):
        print("{:<10} {:<8} {:>8} {:>8} {:>6} {:>6} {:>6} {:>10} {:>5}".format(
            name, "-", "-", "-", "-", "-", "-", "-", "N"))
        continue
    import torch
    b = torch.load(ck, map_location="cpu", weights_only=False)
    m = b.get("metrics") or {}
    cos = b.get("val_cos")
    print("{:<10} {:<8} {:>8} {:>8} {:>6} {:>6} {:>6} {:>10} {:>5}".format(
        name,
        str(b.get("mode") or "-")[:8],
        "{:.4f}".format(cos) if cos is not None else "-",
        "{:.4f}".format(m["mse"]) if m.get("mse") is not None else "-",
        "{:.3f}".format(m["two_way"]) if m.get("two_way") is not None else "-",
        "{:.3f}".format(m["top1"]) if m.get("top1") is not None else "-",
        "{:.3f}".format(m["top5"]) if m.get("top5") is not None else "-",
        str(b.get("n_params") or "-"),
        "Y",
    ))
    if cos is not None:
        rows.append((name, cos))
    diag = os.path.join(d, "diag_best.json")
    if os.path.isfile(diag):
        dj = json.load(open(diag, encoding="utf-8"))
        per_t = dj.get("per_t") or []
        if per_t:
            print("  per_t gamma/attn:", [
                (r.get("t"), round(r.get("gamma_mean", 0), 4), r.get("attn"))
                for r in per_t
            ])
if rows:
    best = max(rows, key=lambda x: x[1])
    print("feature-level leader:", best[0], "cos=", best[1])
PY
