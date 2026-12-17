#!/usr/bin/env bash
# View Exp-R4 results anytime (safe if run interrupted / still running).
# Usage:
#   bash scripts/show_recon_exp4_results.sh
#   bash scripts/show_recon_exp4_results.sh logs/recon_exp4/2026-12-17-12-00
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "STATUS=$(cat logs/recon_exp4/STATUS.txt 2>/dev/null || echo '(none)')"
if [ -f logs/recon_exp4/CURRENT.txt ]; then
  echo "CURRENT=$(cat logs/recon_exp4/CURRENT.txt)"
fi

BASE="${1:-}"
if [ -z "$BASE" ]; then
  if [ -f logs/recon_exp4/CURRENT.txt ]; then
    BASE="$(cat logs/recon_exp4/CURRENT.txt)"
  else
    shopt -s nullglob
    cands=("$ROOT"/logs/recon_exp4/20*)
    shopt -u nullglob
    if [ ${#cands[@]} -eq 0 ]; then
      echo "(no logs/recon_exp4/*)"; exit 0
    fi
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
    best_cos = best_tw = best_t1 = best_t5 = None
    finished = os.path.isfile(os.path.join(d, "prior_best_semantic.pth")) or os.path.isfile(
        os.path.join(d, "mlp_best_semantic.pth")
    ) or (hist and any("val_cos" in h or "cos_mean" in h for h in hist))
    for h in hist:
        if "val_mse" in h:
            best_mse = h["val_mse"] if best_mse is None else min(best_mse, h["val_mse"])
        if "val_cos" in h or "cos_mean" in h:
            c = h.get("val_cos", h.get("cos_mean"))
            if best_cos is None or c > best_cos:
                best_cos = c
                best_tw = h.get("val_two_way", h.get("two_way", best_tw))
                best_t1 = h.get("val_top1", h.get("top1", best_t1))
                best_t5 = h.get("val_top5", h.get("top5", best_t5))
    for ck in ("prior_best_semantic.pth", "mlp_best_semantic.pth"):
        p = os.path.join(d, ck)
        if os.path.isfile(p):
            import torch
            blob = torch.load(p, map_location="cpu", weights_only=False)
            best_cos = blob.get("val_cos", best_cos)
            if blob.get("val_mse") is not None:
                best_mse = blob["val_mse"] if best_mse is None else min(best_mse, blob["val_mse"])
            sem = blob.get("semantic") or {}
            best_tw = sem.get("two_way", best_tw)
            best_t1 = sem.get("top1", best_t1)
            best_t5 = sem.get("top5", best_t5)
            finished = True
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
        "best_top5": best_t5,
        "finished": finished,
        "dir": d,
    })

print("===============================================================")
print("All Exp-R4 runs under", base)
print("===============================================================")
print("{:<6} {:>6} {:>5} {:>8} {:>8} {:>6} {:>6} {:>6}  {}".format(
    "ID", "scale", "clip", "val_mse", "val_cos", "2way", "top1", "top5", "status"))
for r in rows:
    st = "done" if r["finished"] else "partial/missing"
    print("{:<6} {:>6} {:>5} {:>8} {:>8} {:>6} {:>6} {:>6}  {}".format(
        r["id"],
        str(r["scale"]) if r["scale"] is not None else "-",
        str(r["clip_sample"]) if r["clip_sample"] is not None else "-",
        "{:.4f}".format(r["best_val_mse"]) if r["best_val_mse"] is not None else "-",
        "{:.4f}".format(r["best_val_cos"]) if r["best_val_cos"] is not None else "-",
        "{:.3f}".format(r["best_two_way"]) if r["best_two_way"] is not None else "-",
        "{:.3f}".format(r["best_top1"]) if r["best_top1"] is not None else "-",
        "{:.3f}".format(r["best_top5"]) if r["best_top5"] is not None else "-",
        st,
    ))

done = [r for r in rows if r["best_val_cos"] is not None]
print("===============================================================")
print("Best metrics (by val_cos among finished/partial with cos)")
print("===============================================================")
if not done:
    print("(no semantic metrics yet — still training or failed)")
else:
    best = max(done, key=lambda r: r["best_val_cos"])
    print("winner_id:", best["id"])
    print("mode:", best["mode"], "scale:", best["scale"], "clip_sample:", best["clip_sample"])
    print("val_cos:", best["best_val_cos"])
    print("val_two_way:", best["best_two_way"])
    print("val_top1:", best["best_top1"])
    print("val_top5:", best["best_top5"])
    print("val_mse:", best["best_val_mse"])
    print("dir:", best["dir"])
    ck = "mlp_best_semantic.pth" if best["id"] == "R4.5" else "prior_best_semantic.pth"
    print("===============================================================")
    print("Next (ONLY after R4 fully done; pick by val_cos once):")
    if best["id"] == "R4.5":
        print("  PRIOR_CKPT={}/{} MODE=mlp bash scripts/run_recon_sdxl.sh".format(best["dir"], ck))
    else:
        print("  PRIOR_CKPT={}/{} MODE=r1 bash scripts/run_recon_sdxl.sh".format(best["dir"], ck))
print("===============================================================")
PY
