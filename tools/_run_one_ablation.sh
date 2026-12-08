#!/bin/bash
# helper for run_ablations.sh: $1 = arm name, remaining args are passed to ablate.py
cd "$(dirname "$0")/.."
n=$1
echo "[$(date +%T)] start $n"
.venv/bin/python -I tools/ablate.py --name "$@" > "logs/abl_${n}.log" 2>&1
code=$?
echo "[$(date +%T)] done  $n (exit $code)"
