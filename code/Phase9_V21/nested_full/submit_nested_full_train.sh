#!/bin/bash
# Fully nested end-to-end Stage 1 (D1 + D2 + DWI mask), npj DM revision, Oct 2026.
# 25 array tasks = nested_full/models.tsv: tasks 0-4 outer model k (folds != k -> predicts fold k),
# tasks 5-24 inner model (k, j) (folds not in {k, j} -> predicts fold j).
# Recipe = production A2 (v21c, token+FiLM, --modality both, T2+T1, same LR/loss/sampler/seed/EMA) except:
#   --warm-start ''   public DINOv3 pretrained only (no V20, no production checkpoint)
#   --no-clinical     images only (clinical_dim 0)
#   --mask-ct-dwi     no DWI loss / val AUC on CT (structural-0 label)
#   --epochs 40 --patience 5   cold-start schedule, fixed BEFORE any fold result (see nested_full/README.md)
# Each task: zombie-GPU guard -> data/init gate -> train -> checkpoint audit -> inference on its predicted fold.
#   sbatch /path/to/code/Phase9_V21/nested_full/submit_nested_full_train.sh
#
#SBATCH --job-name=nfull_train
#SBATCH --output=/path/to/code/Phase9_V21/logs/nfull_train_%A_%a.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/nfull_train_%A_%a.err
#SBATCH --partition=long
#SBATCH --exclude=argus01,argus02,Alsx2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-24%8
#SBATCH --requeue

set -euo pipefail
T=${SLURM_ARRAY_TASK_ID}
echo "=== nested-full task ${T} on $(hostname) at $(date) ==="
source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}_${T}
export OMP_NUM_THREADS=4
echo "SLURM-assigned CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# GPU guard (adapted from training/submit_nestedcv_cd.sh). Other users' jobs on argus03/04 use GPUs without a
# SLURM gres reservation, so the assigned GPU can be busy. Wait in place (poll every 5 min, up to 2 h) for it to free,
# then requeue (cap 200 requeues). No self-exclusion: both training nodes can be busy at the same time (21 Oct 2026).
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES:-0} 2>/dev/null | head -1 | tr -d " "; }
USED_MB=$(gpu_used); WAITED=0
while [[ -n "$USED_MB" && "$USED_MB" -gt 2000 && ${WAITED} -lt 7200 ]]; do
  echo "GPU $(hostname):${CUDA_VISIBLE_DEVICES} busy (${USED_MB} MiB used by other procs); waiting (${WAITED}s) $(date +%H:%M)"
  sleep 300; WAITED=$((WAITED + 300)); USED_MB=$(gpu_used)
done
if [[ -n "$USED_MB" && "$USED_MB" -gt 2000 ]]; then
  mkdir -p /path/to/data/Phase9_V21/state 2>/dev/null
  RETRY_FILE=/path/to/data/Phase9_V21/state/nfull_retry_${SLURM_ARRAY_JOB_ID}_${T}
  TRIES=$(cat ${RETRY_FILE} 2>/dev/null || echo 0); TRIES=$((TRIES + 1)); echo ${TRIES} > ${RETRY_FILE}
  if [[ ${TRIES} -le 200 ]]; then
    echo "BUSY_GPU on $(hostname):${CUDA_VISIBLE_DEVICES} after 2 h (${USED_MB} MiB); requeue attempt ${TRIES}/200"
    scontrol requeue ${SLURM_ARRAY_JOB_ID}_${T} 2>&1 || true
    sleep 60
    exit 75
  else
    echo "ZOMBIE_GPU: ${TRIES} retries exhausted; failing for human review."; exit 99
  fi
fi
echo "GPU is free (${USED_MB:-unknown} MiB used by other procs). Proceeding."
if [ -z "${HF_TOKEN:-}" ] && [ ! -f ~/.cache/huggingface/token ]; then
  echo "ERROR: no HF token (DINOv3 is gated)"; exit 1
fi

CODE=/path/to/code/Phase9_V21
BASE=/path/to/data/Phase9_V21
cd ${CODE}
LINE=$(awk -F'\t' -v t=${T} 'NR > 1 && $1 == t' nested_full/models.tsv)
[ -n "${LINE}" ] || { echo "ERROR: task ${T} not in models.tsv"; exit 1; }
OUTER=$(echo "${LINE}" | cut -f2); ROLE=$(echo "${LINE}" | cut -f3); PRED_FOLD=$(echo "${LINE}" | cut -f4)
DATA_DIR=$(echo "${LINE}" | cut -f5); RUN=$(echo "${LINE}" | cut -f6)
CKDIR=${BASE}/checkpoints/${RUN}
PRED_DIR=${BASE}/predictions/nested_full_img/outer_${OUTER}
echo "task ${T}: outer ${OUTER} role ${ROLE} predicts fold ${PRED_FOLD} | data ${DATA_DIR} | run ${RUN}"
if [ -f "${CKDIR}/training_history.json" ]; then
  echo "ERROR: ${CKDIR} already holds a finished training; refusing to overwrite"; exit 1
fi

# pre-flight gate: 0 patient overlap with the outer fold and the predicted fold, init = DINOv3 only
python nested_full/check_nested_full.py --tasks ${T}

python -u training/train_mil_v21.py \
  --arch v21c --conditioning film --modality both \
  --warm-start "" --no-clinical --mask-ct-dwi \
  --epochs 40 --patience 5 \
  --data-dir ${DATA_DIR} \
  --run-name ${RUN}

# post-hoc audit of the saved checkpoint (no warm start, images only, DWI mask, right data_dir)
python nested_full/check_nested_full.py --tasks ${T} --audit

mkdir -p ${PRED_DIR}
for MOD in mr ct; do
  OUTF=${PRED_DIR}/${ROLE}_${MOD}.csv
  [ -f "${OUTF}" ] && { echo "ERROR: ${OUTF} exists; refusing to overwrite"; exit 1; }
  python -u inference/run_inference_v21.py \
    --ckpt ${CKDIR}/best_model.pt --data-csv ${DATA_DIR}/test.csv --modality ${MOD} \
    --scaler ${CKDIR}/clinical_scaler.joblib --output ${OUTF}
done
echo "=== nested-full task ${T} (outer ${OUTER} ${ROLE}) done at $(date) ==="
