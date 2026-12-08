#!/bin/bash
#SBATCH --job-name=v21_smoke
#SBATCH --output=/path/to/code/Phase9_V21/logs/v21_smoke_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/v21_smoke_%j.err
#SBATCH --partition=long
#SBATCH --nodelist=argus03
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00

# Smoke test on a COMPUTE node (argus01 has older GLIBC -> triton/bitsandbytes import fails;
# compute nodes match the cached triton .so). Validates V21 model build + V20 warm-start + forward.
echo "Node: $(hostname) | Job: ${SLURM_JOB_ID}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}
export OMP_NUM_THREADS=4
cd /path/to/code/Phase9_V21
python -u scripts/smoke_test_v21.py
echo "Exit: $?"
