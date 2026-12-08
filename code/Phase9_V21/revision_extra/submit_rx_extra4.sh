#!/bin/bash
# A42-A45 (cpu_extra4.py) and the fully nested Stage 2 for the no-prior steroid / biologic cohorts (CPU, argus01).
# New outputs only; every script refuses to overwrite.
#SBATCH --job-name=rx_extra4
#SBATCH --output=/path/to/code/Phase9_V21/logs/rx_extra4_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/rx_extra4_%j.err
#SBATCH --partition=normal
#SBATCH --nodelist=argus01
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
export CROHN_OUTCOMES_VERSION=v3 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
cd /path/to/code/Phase9_V21
echo "===== cpu_extra4 $(date)"
python -u revision_extra/cpu_extra4.py --only A42,A44,A45
for COH in no_prior_steroid no_prior_biologic; do
  echo "===== nested Stage 2, cohort ${COH} $(date)"
  CROHN_COHORT=${COH} python -u nested_full/nested_full_stage2.py
done
echo "===== ALL DONE $(date)"
