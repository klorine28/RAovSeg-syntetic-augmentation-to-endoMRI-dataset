#!/bin/bash
# =============================================================================
# G1 matched-pair rerun: ONE job = one arm x one seed, ovary only.
#   ARM=real   real-only baseline (no --extra-train-dir)
#   ARM=spade  real + SPADE+PatchGAN (corrected) synthetic, filtered by the split file
# Both arms read the same fixed patient-level split (SPLIT_FILE); --seed only sets
# init / augmentation / shuffling. ResClass threshold stays 0.6 (evaluate.py default).
#
# Submit (from the repo root on Stanage, after preflight.sh passes):
#   bash scripts/g1/submit_g1.sh        (prints the 10 sbatch lines; add --go to submit)
# =============================================================================
#SBATCH --job-name=g1
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=82G
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=logs/g1_%x_%j.out
#SBATCH --error=logs/g1_%x_%j.err

set -euo pipefail
export MKL_THREADING_LAYER=GNU
: "${ARM:?set ARM=real|spade}"; : "${SEED:?set SEED}"

module purge
module load Anaconda3/2024.02-1
module load cuDNN/8.9.2.26-CUDA-12.1.1
set +u; source activate synth_mri; set -u

ROOT=/mnt/parscratch/users/$USER/synth_mri
cd $ROOT/EndometriosisDataset
SPLIT_FILE=${SPLIT_FILE:-$ROOT/EndometriosisDataset/data/splits/g1_split.json}
DATA_DIR=$ROOT/EndometriosisDataset/UT-EndoMRI/D2_TCPW
SYNTH_DIR=$ROOT/synth_volumes/exp1c_spade_fixed
OUT_BASE=$ROOT/runs/g1_${ARM}_seed${SEED}
mkdir -p $OUT_BASE/processed $OUT_BASE/models $OUT_BASE/predictions_ov logs

echo "=== JOB ${SLURM_JOB_ID:-local} on $(hostname)  arm=$ARM seed=$SEED  $(date) ==="
echo "code: $(git rev-parse --short HEAD 2>/dev/null || echo not-a-git-checkout)"
md5sum src/RaovSeg_recreation/{split_file,train_resclass,train_attuseg,preprocess,evaluate}.py | tee $OUT_BASE/code_md5.txt
cp $SPLIT_FILE $OUT_BASE/split_used.json
sha256sum $SPLIT_FILE | tee $OUT_BASE/split_used.sha256
nvidia-smi || true

echo ">>> [1/4] preprocess"
if [ "$ARM" = "spade" ]; then
  python src/RaovSeg_recreation/preprocess.py --data-dir $DATA_DIR \
    --extra-train-dir $SYNTH_DIR --output-dir $OUT_BASE/processed
elif [ "$ARM" = "real" ]; then
  python src/RaovSeg_recreation/preprocess.py --data-dir $DATA_DIR \
    --output-dir $OUT_BASE/processed
else
  echo "unknown ARM=$ARM"; exit 2
fi

echo ">>> [2/4] train_resclass"
python src/RaovSeg_recreation/train_resclass.py \
  --data-dir $OUT_BASE/processed/train_val --output-dir $OUT_BASE/models \
  --seed $SEED --target ov --split-file $SPLIT_FILE

echo ">>> [3/4] train_attuseg"
python src/RaovSeg_recreation/train_attuseg.py \
  --data-dir $OUT_BASE/processed/train_val --output-dir $OUT_BASE/models \
  --seed $SEED --target ov --split-file $SPLIT_FILE

echo ">>> [4/4] evaluate (8 test patients)"
python src/RaovSeg_recreation/evaluate.py \
  --test-dir $OUT_BASE/processed/test --models-dir $OUT_BASE/models \
  --output-dir $OUT_BASE/predictions_ov --target ov \
  --metrics-out $OUT_BASE/metrics_ov.json

echo "=== finished: $(date) ==="
