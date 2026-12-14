#!/usr/bin/env bash
# Show Exp1 completed / in-progress metrics (Val + Best). Safe while runner is live.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_show_exp_common.sh"

LOGDIR="$ROOT/logs/exp1"
_show_runner "$LOGDIR"

echo ""
echo "================ Exp1 per-cell metrics ================"

print_cell() {
  local id="$1" label="$2" pattern="$3"
  echo ""
  echo "########## ${id} ${label} ##########"
  local found=0
  # Prefer logs/exp1/train_*.log matching pattern
  shopt -s nullglob
  for f in "$LOGDIR"/train_${pattern}.log; do
    found=1
    echo "--- $(basename "$f") ---"
    _extract_block "$f"
  done
  shopt -u nullglob
  if [ "$found" -eq 0 ]; then
    echo "(no train log matching ${pattern})"
  fi
}

# 1.1 MultiBlur
for seed in 21 42 2026; do
  print_cell "1.1" "MultiBlur Static seed=$seed" "1.1_multiblur_static_s${seed}"
done

# 1.2 ⑥ Static
for seed in 21 42 2026; do
  print_cell "1.2" "⑥ Static seed=$seed" "1.2_rgb_disk_lf6_hf6_static_s${seed}"
done

# 1.3 ⑩ D2 λ=0.1
for seed in 21 42 2026; do
  print_cell "1.3" "⑩ D2 λ=0.1 seed=$seed" "1.3_rgb_disk_lf6_hf6_dyn_ctx_ld0p1_s${seed}"
done

echo ""
echo "================ 3-seed Val/Best summary (finished cells only) ================"
python - <<'PY'
import os, re
from collections import defaultdict

logdir = os.path.join(os.getcwd(), 'logs', 'exp1')

def avg_top1(path, best=False):
    text = open(path, encoding='utf-8', errors='ignore').read()
    if best:
        m = re.search(r'Best metrics.*?AVG top_1_acc:\s*([0-9.]+)', text, re.S)
    else:
        m = re.search(r'All metrics \(selected by validation set\).*?AVG top_1_acc:\s*([0-9.]+)', text, re.S)
    return float(m.group(1)) if m else None

groups = defaultdict(dict)  # method -> seed -> (val, best)
patterns = {
    '1.1 MultiBlur Static': '1.1_multiblur_static_s{}.log',
    '1.2 ⑥ Static': '1.2_rgb_disk_lf6_hf6_static_s{}.log',
    '1.3 ⑩ D2 λ=0.1': '1.3_rgb_disk_lf6_hf6_dyn_ctx_ld0p1_s{}.log',
}
for name, pat in patterns.items():
    for seed in (21, 42, 2026):
        f = os.path.join(logdir, pat.format(seed))
        if not os.path.isfile(f):
            continue
        v, b = avg_top1(f, False), avg_top1(f, True)
        if v is not None:
            groups[name][seed] = (v, b)

for name, seeds in groups.items():
    print(f'\n{name}')
    vals, bests = [], []
    for seed in (21, 42, 2026):
        if seed not in seeds:
            print(f'  seed {seed}: (pending)')
            continue
        v, b = seeds[seed]
        vals.append(v); bests.append(b)
        print(f'  seed {seed}: Val Top-1={v:.3f}  Best Top-1={b:.3f}')
    if len(vals) >= 2:
        import statistics as st
        print(f'  Val  mean±std = {st.mean(vals):.3f}±{st.pstdev(vals):.3f}  (n={len(vals)})')
        print(f'  Best mean±std = {st.mean(bests):.3f}±{st.pstdev(bests):.3f}  (n={len(bests)})')
    elif len(vals) == 1:
        print(f'  (need ≥2 seeds for mean±std)')
PY

echo ""
echo "Tip: live follow -> tail -f logs/exp1/runner.log"
