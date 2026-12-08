#!/bin/sh
cd "$(dirname "$0")/.."
mkdir -p logs
exec uv run python -m exp375.dataset md-frames --split "${1:-pilot30}" --workers 4 >> logs/md_frames_$1.log 2>&1
