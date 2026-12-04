#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${1:-0}
for METHOD in nomb mb; do
  for SEED in 101 202 303 404 505; do
    bash scripts/run_single.sh "$METHOD" "$SEED" "$SEED" "$GPU"
  done
  for DATA_SEED in 101 303; do
    bash scripts/run_single.sh "$METHOD" 202 "$DATA_SEED" "$GPU"
  done
done
python scripts/summarize_results.py --outputs outputs --out outputs/reproduction_summary.md
