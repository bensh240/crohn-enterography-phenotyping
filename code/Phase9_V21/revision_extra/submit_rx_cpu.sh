#!/bin/bash
# CPU analyses of revision_extra (argus01/02):
#   sbatch --export=ALL,TASK=eval_a16 ...   eval_variants.py --exp a16      (after the a16 inference array)
#   sbatch --export=ALL,TASK=eval_a15 ...   eval_variants.py --exp a15      (after the a15 inference array)
#   sbatch --export=ALL,TASK=cpu_extra,ONLY=A7:A12PR:A21:A22 ...   cpu_extra.py (colons: --export splits on commas)
#SBATCH --job-name=rx_cpu
#SBATCH --output=/path/to/code/Phase9_V21/logs/rx_cpu_%x_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/rx_cpu_%x_%j.err
#SBATCH --partition=normal
#SBATCH --exclude=Alsx2,argus03,argus04
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
set -euo pipefail
: "${TASK:?}"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
export CROHN_OUTCOMES_VERSION=v3 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
cd /path/to/code/Phase9_V21
echo "== $TASK on $(hostname) $(date)"
case "$TASK" in
  eval_a16) python -u revision_extra/eval_variants.py --exp a16 ;;
  eval_a15) python -u revision_extra/eval_variants.py --exp a15 ;;
  cpu_extra) python -u revision_extra/cpu_extra.py --only "${ONLY//:/,}" ;;   # ONLY=A12PR:A21 (sbatch --export splits on commas)
  ct_contrast) python -u revision_extra/ct_contrast.py ;;
  qc_crops) python -u revision_extra/qc_crops.py ;;
  *) echo "unknown TASK $TASK"; exit 2 ;;
esac
echo "===== $TASK DONE $(date)"
