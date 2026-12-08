#!/bin/bash
#SBATCH --job-name=inf_a1_token_cd
#SBATCH --output=/path/to/code/Phase9_V21/logs/inf_a1_token_cd_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/inf_a1_token_cd_%j.err
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=02:00:00
source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}
cd /path/to/code/Phase9_V21
python -u inference/run_inference_v21.py     --ckpt /path/to/data/Phase9_V21/checkpoints/v21c_a1_token_cd/best_model.pt     --data-csv /path/to/data/Phase9_V21/clean_cd/phase1_detection_cd_test.csv     --modality both     --scaler /path/to/data/Phase9_V21/checkpoints/v21c_a1_token_cd/clinical_scaler.joblib     --output /path/to/data/Phase9_V21/predictions/a1_token_cd_test.csv
echo "Exit: $? | End: $(date)"
