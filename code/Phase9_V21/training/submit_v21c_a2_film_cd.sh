#!/bin/bash
#SBATCH --job-name=v21c_a2_film_cd
#SBATCH --output=/path/to/code/Phase9_V21/logs/v21c_a2_film_cd_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/v21c_a2_film_cd_%j.err
#SBATCH --partition=long
#SBATCH --nodelist=argus03
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=14-00:00:00

# CLEAN A-Z retrain: A2 (V21-C token + FiLM) on the CD-only dataset (UC excluded,
# leakage-fixed split). Same config as production submit_v21c_a2_film.sh; only the
# data source changed via --data-dir.
echo "=== A2 CLEAN (CD-only): V21-C token + FiLM (no DSBN) ==="
echo "Start: $(date) | Node: $(hostname) | Job: ${SLURM_JOB_ID}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}
export OMP_NUM_THREADS=4
echo "SLURM-assigned CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
if [ -z "$HF_TOKEN" ] && [ ! -f ~/.cache/huggingface/token ]; then echo "ERROR: no HF token (DINOv3 gated)"; exit 1; fi
cd /path/to/code/Phase9_V21

python -u training/train_mil_v21.py --arch v21c --conditioning film --modality both \
    --data-dir /path/to/data/Phase9_V21/data_clean_cd \
    --warm-start /path/to/data/Phase8_DINOv3_V20/checkpoints/v20_dinov3/best_model.pt \
    --run-name v21c_a2_film_cd

echo "Exit: $? | End: $(date)"
