#!/usr/bin/env bash
# Legacy name → redirects to Exp-R5/R6/R7 (MLP spatiotemporal + dynamic prior).
# Prefer: bash scripts/run_recon_exp_r567.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$ROOT/scripts/run_recon_exp_r567.sh" "$@"
