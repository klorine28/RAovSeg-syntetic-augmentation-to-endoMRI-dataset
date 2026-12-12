#!/bin/bash
# G1: 5 seeds x 2 arms = 10 jobs, single 24/6 split (seed 42).
# Prints the sbatch lines; run with --go to actually submit.
# Before: cp the chosen split (keep5 or drop5) to data/splits/g1_split.json
set -euo pipefail
cd /mnt/parscratch/users/$USER/synth_mri/EndometriosisDataset
SPLIT=data/splits/g1_split.json
[ -f $SPLIT ] || { echo "missing $SPLIT"; exit 1; }
echo "split: $(sha256sum $SPLIT)"
mkdir -p logs
for S in 0 1 2 3 4; do
  for ARM in real spade; do
    CMD="sbatch --job-name=g1_${ARM}_s${S} --export=ALL,ARM=${ARM},SEED=${S} scripts/g1/run_g1.sh"
    if [ "${1:-}" = "--go" ]; then $CMD; else echo "$CMD"; fi
  done
done
