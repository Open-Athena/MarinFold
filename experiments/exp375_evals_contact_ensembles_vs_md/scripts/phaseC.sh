#!/bin/zsh
# Phase C (approved 2026-11-15): pilot30 at T=0.7 and T=1.3, 256 samples, bf16, bs32. Re-run to resume.
set -u
cd "$(dirname "$0")/.."; source checkpoints/ENV.sh
caffeinate -i -s -m -w $$ &   # keep the Mac awake while this script runs (lid must stay open)
for T in 0.7 1.3; do
  echo "== C T=$T pilot30 x256 $(date)"
  uv run python -m exp375.runner --proteins data/proteins.parquet --split pilot30 --n-samples 256 --batch-size 32 --temperature $T
done
echo "== PHASE C COMPLETE $(date)"
