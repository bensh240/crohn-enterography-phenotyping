#!/bin/bash
# Held-out validations + production seeds (D1, D8; decided 22 Oct 2026).
# Tasks = heldout_full/models.tsv: 0-2 production seeds 42/43/44 (data_clean_cd split), then per experiment
# (loco_A, loco_B, loco_C, out_3T, ct_GE, ct_PHILIPS) one outer + 5 inner models. Same recipe and gates as nested_full:
#   --warm-start '' --no-clinical --mask-ct-dwi --epochs 40 --patience 5 (+ --seed from the registry)
# Each task: GPU guard (wait in place) -> data gate -> train -> checkpoint audit -> inference
#   (outer / inner: its test.csv; production: train, val and test, for the dev/test Stage 2 of D8).
#   sbatch /path/to/code/Phase9_V21/heldout_full/submit_heldout_train.sh
#
#SBATCH --job-name=hfull_train
#SBATCH --output=/path/to/code/Phase9_V21/logs/hfull_train_%A_%a.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/hfull_train_%A_%a.err
#SBATCH --partition=long
#SBATCH --exclude=Alsx2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-38%10
#SBATCH --requeue

set -euo pipefail
T=${SLURM_ARRAY_TASK_ID}
echo "=== heldout-full task ${T} on $(hostname) at $(date) ==="
source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}_${T}
export OMP_NUM_THREADS=4
echo "SLURM-assigned CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# GPU guard (as nested_full): other users' jobs may use GPUs without a gres reservation; wait in place up to 2 h
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES:-0} 2>/dev/null | head -1 | tr -d " "; }
USED_MB=$(gpu_used); WAITED=0
while [[ -n "$USED_MB" && "$USED_MB" -gt 2000 && ${WAITED} -lt 7200 ]]; do
  echo "GPU $(hostname):${CUDA_VISIBLE_DEVICES} busy (${USED_MB} MiB used by other procs); waiting (${WAITED}s) $(date +%H:%M)"
  sleep 300; WAITED=$((WAITED + 300)); USED_MB=$(gpu_used)
done
if [[ -n "$USED_MB" && "$USED_MB" -gt 2000 ]]; then
  mkdir -p /path/to/data/Phase9_V21/state 2>/dev/null
  RETRY_FILE=/path/to/data/Phase9_V21/state/hfull_retry_${SLURM_ARRAY_JOB_ID}_${T}
  TRIES=$(cat ${RETRY_FILE} 2>/dev/null || echo 0); TRIES=$((TRIES + 1)); echo ${TRIES} > ${RETRY_FILE}
  if [[ ${TRIES} -le 200 ]]; then
    echo "BUSY_GPU on $(hostname):${CUDA_VISIBLE_DEVICES} after 2 h (${USED_MB} MiB); requeue attempt ${TRIES}/200"
    scontrol requeue ${SLURM_ARRAY_JOB_ID}_${T} 2>&1 || true
    sleep 60
    exit 75
  else
    echo "BUSY_GPU: ${TRIES} retries exhausted; failing for human review."; exit 99
  fi
fi
echo "GPU is free (${USED_MB:-unknown} MiB used by other procs). Proceeding."
if [ -z "${HF_TOKEN:-}" ] && [ ! -f ~/.cache/huggingface/token ]; then
  echo "ERROR: no HF token (DINOv3 is gated)"; exit 1
fi

CODE=/path/to/code/Phase9_V21
BASE=/path/to/data/Phase9_V21
REG=${HFULL_REGISTRY:-heldout_full/models.tsv}
cd ${CODE}
LINE=$(awk -F'\t' -v t=${T} 'NR > 1 && $1 == t' ${REG})
[ -n "${LINE}" ] || { echo "ERROR: task ${T} not in ${REG}"; exit 1; }
EXP=$(echo "${LINE}" | cut -f2); ROLE=$(echo "${LINE}" | cut -f3); SEED=$(echo "${LINE}" | cut -f4)
DATA_DIR=$(echo "${LINE}" | cut -f5); RUN=$(echo "${LINE}" | cut -f6)
CKDIR=${BASE}/checkpoints/${RUN}
PRED_DIR=${BASE}/predictions/heldout_full_img/${EXP}
echo "task ${T}: exp ${EXP} role ${ROLE} seed ${SEED} | data ${DATA_DIR} | run ${RUN}"
if [ -f "${CKDIR}/training_history.json" ]; then
  echo "ERROR: ${CKDIR} already holds a finished training; refusing to overwrite"; exit 1
fi

python heldout_full/check_heldout_full.py --registry ${REG} --tasks ${T}

python -u training/train_mil_v21.py \
  --arch v21c --conditioning film --modality both \
  --warm-start "" --no-clinical --mask-ct-dwi \
  --epochs 40 --patience 5 --seed ${SEED} \
  --data-dir ${DATA_DIR} \
  --run-name ${RUN}

python heldout_full/check_heldout_full.py --registry ${REG} --tasks ${T} --audit

mkdir -p ${PRED_DIR}
if [ "${EXP}" = "prod" ]; then SPLITS="train val test"; else SPLITS="test"; fi
for SPLIT in ${SPLITS}; do
  for MOD in mr ct; do
    if [ "${EXP}" = "prod" ]; then OUTF=${PRED_DIR}/${ROLE}_${SPLIT}_${MOD}.csv; else OUTF=${PRED_DIR}/${ROLE}_${MOD}.csv; fi
    [ -f "${OUTF}" ] && { echo "ERROR: ${OUTF} exists; refusing to overwrite"; exit 1; }
    python -u inference/run_inference_v21.py \
      --ckpt ${CKDIR}/best_model.pt --data-csv ${DATA_DIR}/${SPLIT}.csv --modality ${MOD} \
      --scaler ${CKDIR}/clinical_scaler.joblib --output ${OUTF}
  done
done
echo "=== heldout-full task ${T} (${EXP} ${ROLE}) done at $(date) ==="
