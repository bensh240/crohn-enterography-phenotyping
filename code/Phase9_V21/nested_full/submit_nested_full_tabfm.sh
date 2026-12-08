#!/bin/bash
# TabFM head on the fully nested features; argus01 only (TabFM hangs on argus03 GPUs). After submit_nested_full_stage2.sh:
#   sbatch --dependency=afterok:<STAGE2_JOBID> nested_full/submit_nested_full_tabfm.sh
#SBATCH --job-name=nfull_tabfm
#SBATCH --output=/path/to/code/Phase9_V21/logs/nfull_tabfm_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/nfull_tabfm_%j.err
#SBATCH --partition=normal
#SBATCH --nodelist=argus01
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=36:00:00
set -e
source ~/miniconda3/etc/profile.d/conda.sh && conda activate tabfm
export CROHN_OUTCOMES_VERSION=v3 CROHN_COHORT=all OMP_NUM_THREADS=8
best=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -n -r | head -1); if [ -n "$best" ] && [ "$(echo $best | cut -d, -f2 | tr -d " ")" -ge 8000 ]; then export CUDA_VISIBLE_DEVICES=$(echo $best | cut -d, -f1); else export CUDA_VISIBLE_DEVICES=""; fi
echo "host $(hostname) CUDA_VISIBLE_DEVICES=[$CUDA_VISIBLE_DEVICES]"
cd /path/to/code/Phase9_V21
python -u nested_full/nested_full_tabfm.py
echo "===== ALL DONE $(date)"
