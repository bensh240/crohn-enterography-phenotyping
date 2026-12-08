#!/bin/bash
#SBATCH --job-name=v21b_ct_cd
#SBATCH --output=/path/to/code/Phase9_V21/logs/v21b_ct_cd_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/v21b_ct_cd_%j.err
#SBATCH --partition=long
#SBATCH --nodelist=argus03
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=14-00:00:00

echo "=== V21-B: CT specialist (independent, no conditioning) ==="
echo "Start: $(date) | Node: $(hostname) | Job: ${SLURM_JOB_ID}"
echo "Control arm of Option B. Warm-started from V20 MRI (transfer-learning)."
echo ""

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}   # node-local: avoid GLIBC mismatch across argus03/04
# let SLURM assign the GPU (do not override CVD - avoids the job-15122 collision class)
export OMP_NUM_THREADS=4
echo "SLURM-assigned CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

if [ -z "$HF_TOKEN" ] && [ ! -f ~/.cache/huggingface/token ]; then
    echo "ERROR: No HuggingFace token found. DINOv3 is gated."
    exit 1
fi

cd /path/to/code/Phase9_V21

python -u training/train_mil_v21.py \
    --data-dir /path/to/data/Phase9_V21/data_clean_cd \
    --arch v21b \
    --modality ct \
    --warm-start /path/to/data/Phase8_DINOv3_V20/checkpoints/v20_dinov3/best_model.pt \
    --run-name v21b_ct_cd

echo ""
echo "Exit code: $?"
echo "End: $(date)"
