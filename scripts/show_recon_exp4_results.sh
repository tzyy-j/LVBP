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
    best_tw = best_t1 = None
    for h in hist:
        if "val_mse" in h:
            best_mse = h["val_mse"] if best_mse is None else min(best_mse, h["val_mse"])
        if "val_cos" in h or "cos_mean" in h:
            c = h.get("val_cos", h.get("cos_mean"))
            if best_cos is None or c > best_cos:
                best_cos = c
                best_tw = h.get("val_two_way", h.get("two_way", best_tw))
                best_t1 = h.get("val_top1", h.get("top1", best_t1))
    for ck in ("prior_best_semantic.pth", "mlp_best_semantic.pth"):
        p = os.path.join(d, ck)
        if os.path.isfile(p):
            import torch
            blob = torch.load(p, map_location="cpu", weights_only=False)
            best_cos = blob.get("val_cos", best_cos)
            best_mse = blob.get("val_mse", best_mse) if best_mse is not None else blob.get("val_mse")
            sem = blob.get("semantic") or {}
            best_tw = sem.get("two_way", best_tw)
            best_t1 = sem.get("top1", best_t1)
            break
    rows.append({
        "id": name,
        "scale": cfg.get("image_embed_scale"),
        "clip_sample": cfg.get("clip_sample"),
        "mode": cfg.get("mode", "mlp" if "R4.5" in name else "r1"),
        "best_val_mse": best_mse,
        "best_val_cos": best_cos,
        "best_two_way": best_tw,
        "best_top1": best_t1,
        "dir": d,
    })
print("{:<6} {:>6} {:>5} {:>10} {:>8} {:>6} {:>6}".format(
    "ID", "scale", "clip", "val_mse", "val_cos", "2way", "top1"))
for r in rows:
    print("{:<6} {:>6} {:>5} {:>10} {:>8} {:>6} {:>6}".format(
        r["id"],
        str(r["scale"]),
        str(r["clip_sample"]),
        "{:.6f}".format(r["best_val_mse"]) if r["best_val_mse"] is not None else "-",
        "{:.4f}".format(r["best_val_cos"]) if r["best_val_cos"] is not None else "-",
        "{:.3f}".format(r["best_two_way"]) if r["best_two_way"] is not None else "-",
        "{:.3f}".format(r["best_top1"]) if r["best_top1"] is not None else "-",
    ))
print("Pick highest val_cos (pre-registered). SDXL only AFTER selection:")
print("  PRIOR_CKPT=<winner>/prior_best_semantic.pth bash scripts/run_recon_sdxl.sh")
PY
