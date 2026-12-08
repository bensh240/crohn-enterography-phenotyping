#!/bin/bash
#SBATCH --job-name=infer_cd
#SBATCH --output=/path/to/code/Phase9_V21/logs/infer_cd_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/infer_cd_%j.err
#SBATCH --partition=long
#SBATCH --nodelist=argus04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00

echo "=== inference: clean A2 (v21c_a2_film_cd) over the clean CD cohort ==="
echo "Start: $(date) | Node: $(hostname) | Job: ${SLURM_JOB_ID}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}
export OMP_NUM_THREADS=4
cd /path/to/code/Phase9_V21

python -u inference/run_inference_v21.py \
    --ckpt   /path/to/data/Phase9_V21/checkpoints/v21c_a2_film_cd/best_model.pt \
    --data-csv /path/to/data/Phase9_V21/clean_cd/phase1_detection_cd.csv \
    --modality both \
    --scaler /path/to/data/Phase9_V21/checkpoints/v21c_a2_film_cd/clinical_scaler.joblib \
    --output /path/to/data/Phase9_V21/predictions/a2_cd_all.csv

echo "Exit: $? | End: $(date)"
