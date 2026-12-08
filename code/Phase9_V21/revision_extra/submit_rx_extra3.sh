#!/bin/bash
# revision_extra analyses of 26 Oct 2026 (argus01/02 only):
#   sbatch --export=ALL,TASK=cpu3,ONLY=A29:A30:A31:A32:A33:A34:A36:A37 submit_rx_extra3.sh   (colons: --export splits on commas)
#   sbatch --export=ALL,TASK=cpu3,ONLY=A35 submit_rx_extra3.sh
#   sbatch --export=ALL,TASK=time_cpu submit_rx_extra3.sh
#   sbatch --gres=gpu:1 --export=ALL,TASK=time_gpu submit_rx_extra3.sh
#   sbatch --array=0-N --export=ALL,TASK=ts,TSTASK=bowel|aorta,NSHARD=N+1 submit_rx_extra3.sh
#   sbatch --export=ALL,TASK=eval_ct submit_rx_extra3.sh
#SBATCH --job-name=rx_extra3
#SBATCH --output=/path/to/code/Phase9_V21/logs/rx_extra3_%x_%A_%a.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/rx_extra3_%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --exclude=Alsx2,argus03,argus04
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
set -euo pipefail
: "${TASK:?}"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
export CROHN_OUTCOMES_VERSION=v3 OMP_NUM_THREADS=16 NFULL_N_JOBS=8
cd /path/to/code/Phase9_V21
echo "== $TASK on $(hostname) $(date) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-none}"
case "$TASK" in
  cpu3) CUDA_VISIBLE_DEVICES="" python -u revision_extra/cpu_extra3.py --only "${ONLY//:/,}" --procs 16 ;;
  time_cpu) CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 python -u revision_extra/time_infer.py --tag cpu --hide-bnb ;;
  time_gpu) python -u revision_extra/time_infer.py --tag gpu ;;
  ts) CUDA_VISIBLE_DEVICES="" python -u revision_extra/ct_ts_extra.py --task "$TSTASK" --shard "${SLURM_ARRAY_TASK_ID}/${NSHARD}" ;;
  eval_ct) CUDA_VISIBLE_DEVICES="" python -u revision_extra/eval_ct_extra.py ;;
  *) echo "unknown TASK $TASK"; exit 2 ;;
esac
echo "===== $TASK DONE $(date)"
