#!/bin/bash
# A15: regenerate the production test studies with 16/32/64 slices.
#   sbatch --export=ALL,PART=mr,SHARD=0/1 revision_extra/submit_rx_slices.sh          (CPU)
#   sbatch --gres=gpu:1 --export=ALL,PART=ct,SHARD=0/2 revision_extra/submit_rx_slices.sh   (TotalSegmentator)
#SBATCH --job-name=rx_slices
#SBATCH --output=/path/to/code/Phase9_V21/logs/rx_slices_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/rx_slices_%j.err
#SBATCH --partition=normal
#SBATCH --exclude=Alsx2,argus03,argus04
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=08:00:00
set -euo pipefail
: "${PART:?}" "${SHARD:?}"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
cd /path/to/code/Phase9_V21
echo "== $PART $SHARD on $(hostname) $(date)"
python -u revision_extra/make_slices_a15.py --part $PART --shard $SHARD
echo "===== DONE $(date)"
