#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DIR="${1:-}"
if [ -z "$DIR" ]; then
  # latest diagnose run
  shopt -s nullglob
  cands=("$ROOT"/logs/recon_diagnose/20*)
  shopt -u nullglob
  if [ ${#cands[@]} -eq 0 ]; then
    echo "(no logs/recon_diagnose/*)"; exit 0
  fi
  DIR="$(ls -dt "${cands[@]}" | head -n 1)"
fi
echo "DIR=$DIR"
if [ -f "$DIR/report.json" ]; then
  python - <<PY
import json
p=r"""$DIR/report.json"""
r=json.load(open(p,encoding="utf-8"))
print("n=", r.get("n"))
print("R1 meta", r.get("r1_meta"))
print("R2 meta", r.get("r2_meta"))
print("--- scale_probe ---")
print(json.dumps(r.get("scale_probe"), indent=2))
print("--- R3.1 (residual r_t) ---")
r31=r.get("r31") or {}
for row in (r31.get("by_timestep") or [])[:8]:
    print("t={t} ||Z_T||={||Z_T||_mean:.4f} ||gZT||={||gamma Z_T||_mean:.4f} r_t={r_t_mean:.4f}".format(**row))
print("--- R3.2 ---")
r32=r.get("r32") or {}
print("delta_token", r32.get("mean_abs_delta_token"),
      "delta_win", r32.get("mean_abs_delta_window"),
      "unique_argmax", r32.get("n_unique_argmax_tokens"),
      "entropy", r32.get("entropy"))
print("--- R3.3 ---"); print(json.dumps(r.get("r33"), indent=2))
print("--- R3.4 ---"); print(json.dumps(r.get("r34"), indent=2))
print("--- R3.5 ---"); print(json.dumps(r.get("r35"), indent=2))
print("--- R3.6 ---"); print(json.dumps(r.get("r36"), indent=2))
print("--- how_to_read ---"); print(json.dumps(r.get("how_to_read"), indent=2, ensure_ascii=False))
PY
else
  echo "(no report.json)"
fi
if [ -f "$DIR/diagnose.log" ]; then
  echo ""
  echo "----- diagnose.log (tail) -----"
  tail -n 40 "$DIR/diagnose.log"
fi
