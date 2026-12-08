#!/bin/bash
# fig_r1_extra.py (CPU, argus01): R1 figure inputs from the fully nested Stage 2 and the production seeds.
# New outputs only; writes to the test dir given below, copied to clean_cd/v3_outcomes/fig_r1 only if all gates pass.
#SBATCH --job-name=fig_r1x
#SBATCH --output=/path/to/code/Phase9_V21/logs/fig_r1x_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/fig_r1x_%j.err
#SBATCH --partition=normal
#SBATCH --nodelist=argus01
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
export CROHN_OUTCOMES_VERSION=v3 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
export FIG_R1_TEST_DIR=/path/to/code/Phase9_V21/logs/fig_r1x_test_${SLURM_JOB_ID}
mkdir -p "$FIG_R1_TEST_DIR"
cd /path/to/code/Phase9_V21
echo "===== fig_r1_inputs $(date)"
python -u revision_extra/fig_r1_extra.py
echo "===== DONE $(date)"
