#!/usr/bin/env bash
# View Exp-R5/R6/R7 results (safe while runner is live).
# Usage:
#   bash scripts/show_recon_exp_r567_results.sh
#   bash scripts/show_recon_exp_r567_results.sh logs/recon_exp_r567/<stamp>
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "STATUS=$(cat logs/recon_exp_r567/STATUS.txt 2>/dev/null || echo '(none)')"
if [ -f logs/recon_exp_r567/CURRENT.txt ]; then
  echo "CURRENT=$(cat logs/recon_exp_r567/CURRENT.txt)"
fi

BASE="${1:-}"
if [ -z "$BASE" ]; then
  if [ -f logs/recon_exp_r567/CURRENT.txt ]; then
    BASE="$(cat logs/recon_exp_r567/CURRENT.txt)"
  else
    shopt -s nullglob
    cands=("$ROOT"/logs/recon_exp_r567/20*)
    shopt -u nullglob
    if [ ${#cands[@]} -eq 0 ]; then
      echo "(no logs/recon_exp_r567/*)"; exit 0
    fi
    BASE="$(ls -dt "${cands[@]}" | head -n 1)"
  fi
fi
echo "BASE=$BASE"
echo "R4.5 baseline (reference): val_cos≈0.643  MODE=mlp"
echo ""

if [ -f "$BASE/SUMMARY.txt" ]; then
  echo "----- SUMMARY (tail) -----"
  tail -n 50 "$BASE/SUMMARY.txt" || true
  echo ""
fi

python - <<PY
import json, os, glob, re
base = r"""$BASE"""
ORDER = ["R5", "R6", "R7"]
LABEL = {"R5": "mlp_st", "R6": "mlp_static", "R7": "r2"}


def train_finished(d, cfg):
    """True only if train.log shows DONE / finished, not merely mid-run ckpt."""
    logp = os.path.join(d, "train.log")
    if os.path.isfile(logp):
        txt = open(logp, encoding="utf-8", errors="ignore").read()
        if re.search(r"DONE mode=|DONE best_cos=|Prior training finished", txt):
            return True
    hist = []
    hp = os.path.join(d, "history.json")
    if os.path.isfile(hp):
        hist = json.load(open(hp, encoding="utf-8"))
    epochs = int(cfg.get("epochs") or 0)
    if epochs and len(hist) >= epochs:
        return True
    return False


rows = []
for name in ORDER:
    d = os.path.join(base, name)
    if not os.path.isdir(d):
        rows.append({
            "id": name, "mode": LABEL[name], "has_ckpt": False,
            "train_done": False, "best_val_cos": None, "best_two_way": None,
            "best_top1": None, "best_top5": None, "gamma": None, "dir": d,
        })
        continue
    cfg = {}
    if os.path.isfile(os.path.join(d, "config.json")):
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    hist = []
    if os.path.isfile(os.path.join(d, "history.json")):
        hist = json.load(open(os.path.join(d, "history.json"), encoding="utf-8"))
    best_cos = best_tw = best_t1 = best_t5 = gamma = None
    for h in hist:
        c = h.get("val_cos", h.get("cos_mean"))
        if c is None:
            continue
        if best_cos is None or c > best_cos:
            best_cos = c
            best_tw = h.get("two_way", h.get("val_two_way", best_tw))
            best_t1 = h.get("top1", h.get("val_top1", best_t1))
            best_t5 = h.get("top5", h.get("val_top5", best_t5))
            gamma = h.get("gamma", gamma)
    has_ckpt = False
    for ck in ("mlp_best_semantic.pth", "prior_best_semantic.pth"):
        p = os.path.join(d, ck)
        if not os.path.isfile(p):
            continue
        import torch
        blob = torch.load(p, map_location="cpu", weights_only=False)
        best_cos = blob.get("val_cos", best_cos)
        sem = blob.get("semantic") or {}
        best_tw = sem.get("two_way", best_tw)
        best_t1 = sem.get("top1", best_t1)
        best_t5 = sem.get("top5", best_t5)
        gamma = blob.get("gamma", gamma)
        has_ckpt = True
        break
    done = train_finished(d, cfg)
    rows.append({
        "id": name,
        "mode": cfg.get("mode", LABEL[name]),
        "best_val_cos": best_cos,
        "best_two_way": best_tw,
        "best_top1": best_t1,
        "best_top5": best_t5,
        "gamma": gamma,
        "has_ckpt": has_ckpt,
        "train_done": done,
        "dir": d,
    })

print("===============================================================")
print("Exp-R5/R6/R7 under", base)
print("===============================================================")
print("{:<4} {:<12} {:>8} {:>6} {:>6} {:>6} {:>8} {:>5} {:>5}  {}".format(
    "ID", "mode", "val_cos", "2way", "top1", "top5", "gamma", "ckpt", "done", "status"))
for r in rows:
    if r["train_done"]:
        st = "finished"
    elif r["has_ckpt"]:
        st = "training (ckpt exists)"
    elif os.path.isdir(r["dir"]):
        st = "running/partial"
    else:
        st = "missing"
    print("{:<4} {:<12} {:>8} {:>6} {:>6} {:>6} {:>8} {:>5} {:>5}  {}".format(
        r["id"],
        r["mode"],
        "{:.4f}".format(r["best_val_cos"]) if r["best_val_cos"] is not None else "-",
        "{:.3f}".format(r["best_two_way"]) if r["best_two_way"] is not None else "-",
        "{:.3f}".format(r["best_top1"]) if r["best_top1"] is not None else "-",
        "{:.3f}".format(r["best_top5"]) if r["best_top5"] is not None else "-",
        "{:.4f}".format(r["gamma"]) if r["gamma"] is not None else "-",
        "Y" if r["has_ckpt"] else "N",
        "Y" if r["train_done"] else "N",
        st,
    ))

done = [r for r in rows if r["best_val_cos"] is not None]
print("===============================================================")
print("vs R4.5 baseline val_cos≈0.643 — also check top1/top5; R7 needs attn diagnostics")
print("===============================================================")
if not done:
    print("(no semantic metrics yet)")
else:
    best = max(done, key=lambda r: r["best_val_cos"])
    print("leader_id:", best["id"], "mode:", best["mode"], "val_cos:", best["best_val_cos"],
          "train_done:", best["train_done"])
    print("dir:", best["dir"])
    if all(r["train_done"] for r in rows):
        if best["id"] == "R7":
            ck, mode = "prior_best_semantic.pth", "r2"
        else:
            ck, mode = "mlp_best_semantic.pth", best["mode"]
        print("All finished. Next SDXL:")
        print("  PRIOR_CKPT={}/{} MODE={} bash scripts/run_recon_sdxl.sh".format(
            best["dir"], ck, mode))
    else:
        print("(wait until ckpt=Y and done=Y for all before SDXL)")
print("===============================================================")
PY
