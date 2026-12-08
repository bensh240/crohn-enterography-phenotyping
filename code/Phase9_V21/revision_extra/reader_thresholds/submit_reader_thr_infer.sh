#!/bin/bash
# Reader-study operating thresholds (npj DM revision R2, 16 Nov 2026). Inference only.
# One job per fully nested outer Stage-1 model K. Runs inference/run_inference_v21.py (the same code and flags that
# wrote predictions/nested_full_img/outer_K/outer_{mr,ct}.csv) with checkpoints/nested_full_img/outer_K/outer on
#   (a) its early-stopping split data_clean_cd_cv5/fold_K/val.csv -> $RT/preds/outer_K_val_{mr,ct}.csv
#   (b) its reader-study cases ($RT/inputs/outer_K_reader.csv)    -> $RT/preds/outer_K_reader_{mr,ct}.csv
#       (reproduction check against the stored outer_{mr,ct}.csv; the calls use the stored predictions)
# No training, nothing existing is modified, never overwrites an output.
#   sbatch --nodelist=<node> --export=ALL,K=<k> submit_reader_thr_infer.sh
# Dry run (srun): K=<k> RT_OUT=<tmp dir> VAL_CSV=<subset csv> bash submit_reader_thr_infer.sh
#
#SBATCH --job-name=rthr_infer
#SBATCH --output=/path/to/code/Phase9_V21/logs/rthr_infer_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/rthr_infer_%j.err
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -euo pipefail
: "${K:?K is not set}"
[[ "${K}" =~ ^[0-4]$ ]] || { echo "ERROR: K must be 0-4, got ${K}"; exit 1; }
echo "=== reader thresholds inference, outer ${K}, on $(hostname) at $(date) ==="
source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_rthr_${SLURM_JOB_ID:-local}_${K}
export OMP_NUM_THREADS=4
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} || true

CODE=/path/to/code/Phase9_V21
BASE=/path/to/data/Phase9_V21
RT=${RT_OUT:-${BASE}/revision_extra/reader_thresholds}
CK=${BASE}/checkpoints/nested_full_img/outer_${K}/outer
VAL=${VAL_CSV:-${BASE}/data_clean_cd_cv5/fold_${K}/val.csv}
RDR=${READER_CSV:-${RT}/inputs/outer_${K}_reader.csv}
for f in "${CK}/best_model.pt" "${CK}/clinical_scaler.joblib" "${VAL}" "${RDR}"; do
  [ -f "${f}" ] || { echo "ERROR: missing ${f}"; exit 1; }
done
echo "checkpoint sha256 $(sha256sum ${CK}/best_model.pt | cut -c1-16) | val ${VAL} | reader ${RDR}"
mkdir -p ${RT}/preds
cd ${CODE}
for PART in val reader; do
  if [ "${PART}" = "val" ]; then IN=${VAL}; else IN=${RDR}; fi
  for MOD in mr ct; do
    OUTF=${RT}/preds/outer_${K}_${PART}_${MOD}.csv
    [ -e "${OUTF}" ] && { echo "ERROR: ${OUTF} exists; refusing to overwrite"; exit 1; }
    python -u inference/run_inference_v21.py \
      --ckpt ${CK}/best_model.pt --data-csv ${IN} --modality ${MOD} \
      --scaler ${CK}/clinical_scaler.joblib --output ${OUTF}
  done
done
echo "=== outer ${K} done at $(date) ==="
