#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BASE="${1:-}"
if [ -z "$BASE" ]; then
  shopt -s nullglob
  cands=("$ROOT"/logs/recon_exp4/20*)
  shopt -u nullglob
  if [ ${#cands[@]} -eq 0 ]; then
    echo "(no logs/recon_exp4/*)"; exit 0
  fi
  BASE="$(ls -dt "${cands[@]}" | head -n 1)"
fi
echo "BASE=$BASE"
python - <<PY
import json, os, glob
base = r"""$BASE"""
rows = []
for d in sorted(glob.glob(os.path.join(base, "R4.*"))):
    name = os.path.basename(d)
    cfg = {}
    if os.path.isfile(os.path.join(d, "config.json")):
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    hist = []
    if os.path.isfile(os.path.join(d, "history.json")):
        hist = json.load(open(os.path.join(d, "history.json"), encoding="utf-8"))
    best_mse = None
    best_cos = None
    for h in hist:
        if "val_mse" in h:
            best_mse = h["val_mse"] if best_mse is None else min(best_mse, h["val_mse"])
        if "val_cos" in h or "cos_mean" in h:
            c = h.get("val_cos", h.get("cos_mean"))
            best_cos = c if best_cos is None else max(best_cos, c)
    # also peek semantic ckpt
    for ck in ("prior_best_semantic.pth", "mlp_best_semantic.pth"):
        p = os.path.join(d, ck)
        if os.path.isfile(p):
            import torch
            blob = torch.load(p, map_location="cpu", weights_only=False)
            best_cos = blob.get("val_cos", best_cos)
            best_mse = blob.get("val_mse", best_mse)
            break
    rows.append({
        "id": name,
        "scale": cfg.get("image_embed_scale"),
        "clip_sample": cfg.get("clip_sample"),
        "mode": cfg.get("mode", "mlp" if "R4.5" in name else "r1"),
        "best_val_mse": best_mse,
        "best_val_cos": best_cos,
        "dir": d,
    })
print("{:<6} {:>6} {:>5} {:>10} {:>10}".format("ID", "scale", "clip", "val_mse", "val_cos"))
for r in rows:
    print("{:<6} {:>6} {:>5} {:>10} {:>10}".format(
        r["id"],
        str(r["scale"]),
        str(r["clip_sample"]),
        "{:.6f}".format(r["best_val_mse"]) if r["best_val_mse"] is not None else "-",
        "{:.4f}".format(r["best_val_cos"]) if r["best_val_cos"] is not None else "-",
    ))
print("Pick highest val_cos (pre-registered). Then SDXL only for that run.")
PY
