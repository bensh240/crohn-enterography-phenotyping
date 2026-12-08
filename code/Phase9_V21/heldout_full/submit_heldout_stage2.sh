#!/bin/bash
# Stage 2 of one held-out experiment (or the production seeds), CPU on argus01, after its Stage-1 tasks:
#   sbatch --dependency=afterany:<ARRAY>_<t1>:...[,afterok:<NESTED_STAGE2>] --export=ALL,EXP=loco_A,TASKS=3:4:5:6:7:8 heldout_full/submit_heldout_stage2.sh
# TASKS uses colons: sbatch --export splits on commas, so TASKS=3,4,5 would arrive as TASKS=3 (found 24 Oct 2026).
# Audit gate on the experiment's checkpoints first (stops if any is missing or fails).
#SBATCH --job-name=hfull_s2
#SBATCH --output=/path/to/code/Phase9_V21/logs/hfull_stage2_%x_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/hfull_stage2_%x_%j.err
#SBATCH --partition=normal
#SBATCH --nodelist=argus01
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
set -euo pipefail
: "${EXP:?set EXP}" "${TASKS:?set TASKS}"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
export CROHN_OUTCOMES_VERSION=v3 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
cd /path/to/code/Phase9_V21
TASK_LIST="${TASKS//:/,}"
echo "audit tasks: ${TASK_LIST}"
python heldout_full/check_heldout_full.py --tasks ${TASK_LIST} --audit --out heldout_full/gate_audit_${EXP}.json
if [ "${EXP}" = "prod" ]; then python -u heldout_full/prod_seeds_eval.py; else python -u heldout_full/heldout_stage2.py --exp ${EXP}; fi
echo "===== ${EXP} DONE $(date)"
