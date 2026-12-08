#!/bin/zsh
# Phase A (approved 2026-11-14): T=1 bf16 pilot30 x512; pilot10 extended to 1000 (nested);
# fp32 paired check on 3 proteins x256 into raw_samples_fp32/. Re-run this script to resume.
set -u
cd "$(dirname "$0")/.."; source checkpoints/ENV.sh
R="uv run python -m exp375.runner --proteins data/proteins.parquet --batch-size 32 --temperature 1.0"
echo "== A1 pilot30 x512 $(date)";  eval $R --split pilot30 --n-samples 512
echo "== A2 pilot x1000 $(date)";   eval $R --split pilot --n-samples 1000
echo "== A3 fp32 check $(date)"
for pid in 6fbz_B 1sei_A 4zav_A; do
  seq=$(uv run python -c "import pandas as pd;d=pd.read_parquet('data/proteins.parquet');print(d.set_index('protein_id').sequence['$pid'])")
  uv run python -m exp375.runner --protein-id $pid --sequence $seq --n-samples 256 --batch-size 32 \
     --temperature 1.0 --dtype float32 --out raw_samples_fp32
done
echo "== PHASE A COMPLETE $(date)"
