#!/bin/bash
# Stage 2 on the fully nested features (CPU, argus01). Run after all 25 tasks of submit_nested_full_train.sh:
#   sbatch --dependency=afterok:<TRAIN_ARRAY_JOBID> nested_full/submit_nested_full_stage2.sh
# Gate first (all 25 checkpoints audited), then the nested Cox for cohort all (and the no-prior subsets).
#SBATCH --job-name=nfull_s2
#SBATCH --output=/path/to/code/Phase9_V21/logs/nfull_stage2_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/nfull_stage2_%j.err
#SBATCH --partition=normal
#SBATCH --nodelist=argus01
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
export CROHN_OUTCOMES_VERSION=v3 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
cd /path/to/code/Phase9_V21
python nested_full/check_nested_full.py --audit --out nested_full/gate_audit_all25.json
for COH in all no_prior_surgery; do
  echo "===== cohort ${COH} $(date)"
  CROHN_COHORT=${COH} python -u nested_full/nested_full_stage2.py
done
echo "===== ALL DONE $(date)"
