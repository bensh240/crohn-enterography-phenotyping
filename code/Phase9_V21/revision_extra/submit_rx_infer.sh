#!/bin/bash
# A15 / A16 test-time inference, production Stage 1 (new recipe), one array task per seed (0,1,2 -> 42,43,44).
#   sbatch --export=ALL,GROUP=a16 revision_extra/submit_rx_infer.sh      (base16 + t1off, MR)
#   sbatch --export=ALL,GROUP=a15 revision_extra/submit_rx_infer.sh      (k16, k32, k64 on regenerated PNGs, MR + CT)
# Small jobs -> argus01/02 (V100) by the 22.10 routing rule.
#SBATCH --job-name=rx_infer
#SBATCH --output=/path/to/code/Phase9_V21/logs/rx_infer_%x_%A_%a.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/rx_infer_%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --exclude=Alsx2,argus03,argus04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
set -euo pipefail
: "${GROUP:?set GROUP=a16|a15}"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
cd /path/to/code/Phase9_V21
SEEDS=(42 43 44); SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
R=/path/to/data/Phase9_V21/revision_extra
echo "== $GROUP seed $SEED on $(hostname) $(date)"
if [ "$GROUP" = "a16" ]; then
  python -u revision_extra/infer_variant.py --seed $SEED --name base16 --modality mr
  python -u revision_extra/infer_variant.py --seed $SEED --name t1off --modality mr --drop-t1
else
  for K in 16 32 64; do for M in mr ct; do
    python -u revision_extra/infer_variant.py --seed $SEED --name k$K --slices $K --slice-root $R/a15_slices --modality $M
  done; done
fi
echo "===== $GROUP seed $SEED DONE $(date)"
