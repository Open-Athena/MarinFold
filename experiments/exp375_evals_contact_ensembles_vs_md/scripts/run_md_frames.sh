#!/bin/sh
cd "$(dirname "$0")/.."
mkdir -p logs
split="${1:-pilot30}"
exec uv run python -m exp375.dataset md-frames --split "$split" --workers 4 >> "logs/md_frames_$split.log" 2>&1
