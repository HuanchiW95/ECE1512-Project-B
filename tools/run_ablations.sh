#!/bin/bash
# Run all compression ablation arms, N at a time.  Usage: bash tools/run_ablations.sh [parallel_jobs]
# Baseline = lam 1e-4, K 256, straight-through, annealed tau, seed 1512 (trained by the notebook; evaluated here with the same protocol).
cd "$(dirname "$0")/.."
BASE_CKPT=$(ls -d dnn_compression_notebook/runs/solution_baseline_full_* | grep -v partial | head -1)/best_arithmetic.pt
mkdir -p logs
cat <<QUEUE | xargs -P "${1:-3}" -L 1 bash tools/_run_one_ablation.sh
baseline_s1512 --eval-ckpt $BASE_CKPT
lam0 --lam 0
lam1e-3 --lam 1e-3
lam1e-2 --lam 1e-2
soft_only --no-st
fixed_tau --fixed-tau
norelax --norelax
K64 --K 64
K128 --K 128
K512 --K 512
baseline_s1513 --seed 1513
baseline_s1514 --seed 1514
QUEUE
