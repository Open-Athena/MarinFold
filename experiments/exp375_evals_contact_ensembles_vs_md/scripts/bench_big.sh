#!/bin/zsh
cd "$(dirname "$0")/.."; source checkpoints/ENV.sh
r() { uv run python scripts/bench.py "$@" 2>&1 | grep -v "Loading\|rope"; }
r --protein ubq --bs 128 --n 256 --out data/benchmark/big_ubq.json
r --protein gfp --seq MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK --bs 64 --n 128 --out data/benchmark/big_gfp.json
