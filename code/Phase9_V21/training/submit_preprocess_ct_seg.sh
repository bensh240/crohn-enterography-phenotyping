#!/bin/bash
#SBATCH --job-name=ct_seg
#SBATCH --output=/path/to/code/Phase9_V21/logs/ct_seg_%A_%a.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/ct_seg_%A_%a.err
#SBATCH --partition=long
#SBATCH --nodelist=argus03
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=11:00:00
#SBATCH --array=0-11%4

# Full CT bowel-localized preprocessing (TotalSegmentator -> small_bowel+colon
# crop -> 16 slices). 12 array tasks x 300 studies = 3600 (covers ~3,429 CT).
# %4 = at most 4 running at once (argus03 has 4 GPUs). Small chunks (~4.6h each
# at ~55s/study) stay well under the 12h user time limit and requeue automatically,
# so the whole cohort completes without any task hitting TIMEOUT (unlike job 15122/15126).
# Reuses the prior MR crop approach (Phase4_VLM_Extraction/training/run_segmentation.py).

echo "=== CT seg-crop preprocessing | array task ${SLURM_ARRAY_TASK_ID} ==="
echo "Start: $(date) | Node: $(hostname) | Job: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
# DO NOT override CUDA_VISIBLE_DEVICES: SLURM assigns a distinct GPU per array task
# via --gres=gpu:1. Hardcoding it to 0 forced all 4 tasks onto one GPU -> OOM (job 15122).
export OMP_NUM_THREADS=4
echo "SLURM-assigned CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

cd /path/to/code/Phase9_V21

python -u scripts/preprocess_ct_seg.py \
    --chunk-idx ${SLURM_ARRAY_TASK_ID} \
    --chunk-size 300 \
    --out-dir /path/to/data/Phase9_V21/ct_slices_seg \
    --tmp-dir /path/to/data/Phase9_V21/tmp_seg_${SLURM_ARRAY_TASK_ID}

echo ""
echo "Exit code: $?"
echo "End: $(date)"
