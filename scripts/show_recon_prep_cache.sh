#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LOGDIR="$ROOT/logs/recon_prep"
FEAT="$ROOT/logs/recon_cache/features"
echo "================ recon Stage2 cache ================"
if [ -f "$LOGDIR/STATUS_cache.txt" ]; then echo -n "STATUS: "; cat "$LOGDIR/STATUS_cache.txt"; fi
echo "----- runner_cache / cache log (tail) -----"
tail -n 40 "$LOGDIR/runner_cache.log" 2>/dev/null || tail -n 40 "$LOGDIR/cache_features.log" 2>/dev/null || echo "(no cache log)"
echo ""
echo "----- feature files -----"
ls -lh "$FEAT" 2>/dev/null || echo "(no features yet)"
