#!/bin/zsh
# Experiment B (uncertainty vs rollout step): pilot30 x 256 rollouts at T=1.0 with step recording,
# bf16, bs32, base_seed 375 (same seeds/prompts as raw_samples/T1.00, so sorted contact sets are identical).
# Writes raw_samples_steps/T1.00/ ; re-run to resume. Expected ~4 h (see docs/CONTRACT.md REVISION 2).
# Launch (from the experiment dir):
#   zmx run ai.exp375.steps scripts/run_bg.sh logs/phaseB_steps.log scripts/phaseB_steps.sh
set -u
cd "$(dirname "$0")/.."; source checkpoints/ENV.sh
caffeinate -i -s -m -w $$ &   # keep the Mac awake while this script runs (lid must stay open)
echo "== B steps T=1.0 pilot30 x256 $(date)"
uv run python -m exp375.runner --proteins data/proteins.parquet --split pilot30 --n-samples 256 --batch-size 32 --temperature 1.0 --record-steps --out raw_samples_steps
echo "== PHASE B COMPLETE $(date)"
echo "next: uv run python -m exp375.steps --split pilot30"
