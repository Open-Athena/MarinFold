#!/bin/zsh
# usage: run_bg.sh LOG cmd...   (sets HF cache, runs from project root, appends DONE marker)
cd "$(dirname "$0")/.."; source checkpoints/ENV.sh
log=$1; shift
"$@" > $log 2>&1; echo "DONE rc=$?" >> $log
