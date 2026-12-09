#!/bin/zsh
cd "$(dirname "$0")/.."; source checkpoints/ENV.sh
GFP=MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK
r() { uv run python scripts/bench.py "$@" 2>&1 | grep -v "Loading\|rope"; }
r --protein ubq --bs 4,16,32,64 --n 8 --out data/benchmark/sweep_ubq.json
r --protein gfp --seq $GFP --bs 1,4,8,16,32 --n 4 --out data/benchmark/sweep_gfp.json
r --protein ubq --T 0.7 --bs 16 --n 32 --out data/benchmark/ubq_T0.70.json
r --protein ubq --T 1.3 --bs 16 --n 32 --out data/benchmark/ubq_T1.30.json
r --protein ubq --dtype float32 --bs 16 --n 16 --out data/benchmark/ubq_fp32.json
r --protein ubq --device cpu --dtype bfloat16 --bs 4 --n 4 --out data/benchmark/ubq_cpu_bf16.json
r --protein ubq --device cpu --dtype float32 --bs 4 --n 4 --out data/benchmark/ubq_cpu_fp32.json
