#!/bin/bash
# export_attention_r1.py (CPU, argus01): Fig 3c / S6 / S7 attention panels from prod seed_42, gated on stored test preds.
# New output dir only (clean_cd/v3_outcomes/fig_r1/attention_r1). 28 Oct 2026.
#SBATCH --job-name=attn_r1
#SBATCH --output=/path/to/code/Phase9_V21/logs/attn_r1_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/attn_r1_%j.err
#SBATCH --partition=normal
#SBATCH --nodelist=argus01
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
export OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
cd /path/to/code/Phase9_V21
echo "===== attn_r1 $(date)"
python -u revision_extra/export_attention_r1.py
echo "===== DONE $(date)"
