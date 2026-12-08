#!/bin/bash
# Nested-CV inference on clean CD: 5 tasks (one per outer fold), production a2 only.
# Each fold's model predicts ONLY its held-out outer-fold studies -> clean OOF probabilities.
#
#SBATCH --job-name=v21_ncv_infer_cd
#SBATCH --output=/path/to/code/Phase9_V21/logs/ncv_infer_cd_%A_%a.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/ncv_infer_cd_%A_%a.err
#SBATCH --partition=long
#SBATCH --exclude=argus01,argus02,Alsx2,argus04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-4%3

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}

FOLD=${SLURM_ARRAY_TASK_ID}
VARIANT=a2
BASE=/path/to/data/Phase9_V21
CKPT=${BASE}/checkpoints/nestedcv_cd/fold_${FOLD}/${VARIANT}/best_model.pt
SCALER=${BASE}/checkpoints/nestedcv_cd/fold_${FOLD}/${VARIANT}/clinical_scaler.joblib
TEST_CSV=${BASE}/data_clean_cd_cv5/fold_${FOLD}/test.csv
OUT_DIR=${BASE}/predictions/nestedcv_cd/fold_${FOLD}
mkdir -p ${OUT_DIR}

cd /path/to/code/Phase9_V21
for MOD in mr ct; do
  python -u inference/run_inference_v21.py \
    --ckpt ${CKPT} \
    --data-csv ${TEST_CSV} \
    --modality ${MOD} \
    --scaler ${SCALER} \
    --output ${OUT_DIR}/${VARIANT}_${MOD}_test.csv
done
echo "=== inference fold ${FOLD} done at $(date) ==="
