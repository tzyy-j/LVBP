#!/usr/bin/env bash
# Show Exp-R8–R11 results (safe while running).
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "STATUS=$(cat logs/recon_exp_r8_r11/STATUS.txt 2>/dev/null || echo '(none)')"
BASE="${1:-}"
if [ -z "$BASE" ]; then
  if [ -f logs/recon_exp_r8_r11/CURRENT.txt ]; then
    BASE="$(cat logs/recon_exp_r8_r11/CURRENT.txt)"
  else
    shopt -s nullglob
    cands=("$ROOT"/logs/recon_exp_r8_r11/20*)
    shopt -u nullglob
    if [ ${#cands[@]} -eq 0 ]; then echo "(no runs)"; exit 0; fi
    BASE="$(ls -dt "${cands[@]}" | head -n 1)"
  fi
fi
echo "BASE=$BASE"
echo ""
if [ -f "$BASE/SUMMARY.txt" ]; then
  echo "----- SUMMARY (tail) -----"
  tail -n 60 "$BASE/SUMMARY.txt" || true
  echo ""
fi

python - <<PY
import json, os, glob, re
base = r"""$BASE"""
ORDER = ["R8.1","R8.2","R8.3","R9","R10-A","R10-B","R10-C","R10-D","R11"]

def finished(d, cfg):
    logp = os.path.join(d, "train.log")
    if os.path.isfile(logp):
        t = open(logp, encoding="utf-8", errors="ignore").read()
        if re.search(r"DONE mode=", t):
            return True
    hp = os.path.join(d, "history.json")
    if os.path.isfile(hp):
        hist = json.load(open(hp, encoding="utf-8"))
        ep = int((cfg or {}).get("epochs") or 0)
        if ep and len(hist) >= ep:
            return True
    return False

print("{:<8} {:<10} {:<12} {:>8} {:>8} {:>6} {:>6} {:>6} {:>6} {:>10} {:>5} {:>5}".format(
    "ID","mode","loss","cos","mse","nr","2way","top1","top5","params","ckpt","done"))
rows=[]
for name in ORDER:
    d=os.path.join(base,name)
    cfg={}
    if os.path.isfile(os.path.join(d,"config.json")):
        cfg=json.load(open(os.path.join(d,"config.json"),encoding="utf-8"))
    has=os.path.isfile(os.path.join(d,"model_best_semantic.pth"))
    done=finished(d,cfg) if os.path.isdir(d) else False
    cos=mse=nr=tw=t1=t5=params=loss=mode=None
    if has:
        import torch
        b=torch.load(os.path.join(d,"model_best_semantic.pth"),map_location="cpu",weights_only=False)
        cos=b.get("val_cos")
        m=b.get("metrics") or {}
        mse=m.get("mse"); nr=m.get("norm_ratio"); tw=m.get("two_way"); t1=m.get("top1"); t5=m.get("top5")
        params=b.get("n_params"); loss=b.get("loss"); mode=b.get("mode")
    else:
        mode=cfg.get("mode"); loss=cfg.get("loss_resolved") or cfg.get("loss")
    print("{:<8} {:<10} {:<12} {:>8} {:>8} {:>6} {:>6} {:>6} {:>6} {:>10} {:>5} {:>5}".format(
        name,
        str(mode or "-")[:10],
        str(loss or "-")[:12],
        "{:.4f}".format(cos) if cos is not None else "-",
        "{:.4f}".format(mse) if mse is not None else "-",
        "{:.3f}".format(nr) if nr is not None else "-",
        "{:.3f}".format(tw) if tw is not None else "-",
        "{:.3f}".format(t1) if t1 is not None else "-",
        "{:.3f}".format(t5) if t5 is not None else "-",
        str(params) if params is not None else "-",
        "Y" if has else "N",
        "Y" if done else "N",
    ))
    if cos is not None:
        rows.append((name,cos,d))

if os.path.isfile(os.path.join(base,"R8_BEST_LOSS.txt")):
    print("R8_BEST_LOSS:", open(os.path.join(base,"R8_BEST_LOSS.txt"),encoding="utf-8").read().strip())
if rows:
    best=max(rows,key=lambda x:x[1])
    print("feature-level leader:", best[0], "cos=", best[1], "dir=", best[2])

# R10-D SDXL metrics if present (prefer matching stamp)
import glob as G
stamp = os.path.basename(base.rstrip("/\\"))
cands = []
for pat in (
    "logs/recon_sdxl_r10d/{}/**/metrics_summary.csv".format(stamp),
    "logs/recon_sdxl_r10d/{}/metrics_summary.csv".format(stamp),
    "logs/recon_sdxl_r10d/*/metrics_summary.csv",
):
    cands.extend(sorted(G.glob(pat, recursive=True), reverse=True))
seen = set()
for p in cands:
    if p in seen:
        continue
    seen.add(p)
    print("----- SDXL metrics", p, "-----")
    print(open(p, encoding="utf-8").read())
    break
PY
