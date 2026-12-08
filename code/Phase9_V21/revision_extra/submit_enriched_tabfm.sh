#!/bin/bash
# 11 Nov 2026: TabFM head with the ENRICHED clinical model as primary (S2_PRIMARY=enriched). Same node and environment as
# the validated TabFM runs (argus01, conda env tabfm; TabFM hangs on the argus03 GPUs).
#   sbatch --export=ALL,TASK=nested  --dependency=afterok:<s2_all job> submit_enriched_tabfm.sh
#   sbatch --export=ALL,TASK=heldout submit_enriched_tabfm.sh
#SBATCH --job-name=enr_tabfm
#SBATCH --output=/path/to/code/Phase9_V21/logs/enr_%x_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/enr_%x_%j.err
#SBATCH --partition=normal
#SBATCH --nodelist=argus01
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=36:00:00
set -euo pipefail
: "${TASK:?}"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate tabfm
export CROHN_OUTCOMES_VERSION=v3 CROHN_COHORT=${COH:-labfix} S2_PRIMARY=enriched OMP_NUM_THREADS=8
best=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -n -r | head -1); if [ -n "$best" ] && [ "$(echo $best | cut -d, -f2 | tr -d " ")" -ge 8000 ]; then export CUDA_VISIBLE_DEVICES=$(echo $best | cut -d, -f1); else export CUDA_VISIBLE_DEVICES=""; fi
echo "== $TASK on $(hostname) CUDA_VISIBLE_DEVICES=[$CUDA_VISIBLE_DEVICES] $(date)"
cd /path/to/code/Phase9_V21
case "$TASK" in
  nested)  python -u nested_full/nested_full_tabfm.py ;;
  heldout) python -u revision_extra/heldout_tabfm.py ;;
  *) echo "unknown TASK $TASK"; exit 2 ;;
esac
echo "===== $TASK DONE $(date)"
