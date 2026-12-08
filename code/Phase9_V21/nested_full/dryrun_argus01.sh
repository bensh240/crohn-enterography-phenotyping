#!/bin/bash
# Dry run of the nested-full recipe on argus01 (testing node): tiny subset of outer 0 / inner 1, 1 epoch,
# exact training flags of submit_nested_full_train.sh, then inference, checkpoint audit and dryrun_verify.py.
# Writes only ~/tmp_nfull_dryrun/ and checkpoints/nested_full_dryrun/ (both disposable).
#
#SBATCH --job-name=nfull_dry
#SBATCH --output=/path/to/code/Phase9_V21/logs/nfull_train_dryrun_999.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/nfull_train_dryrun_999.err
#SBATCH --partition=debug
#SBATCH --nodelist=argus01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}
CODE=/path/to/code/Phase9_V21
SRC=/path/to/data/Phase9_V21/data_nested_full/outer_0/inner_1
TMP=~/tmp_nfull_dryrun
RUN=nested_full_dryrun/outer_0/inner_1
rm -rf ${TMP} /path/to/data/Phase9_V21/checkpoints/nested_full_dryrun
mkdir -p ${TMP}/data
cd ${CODE}
python - <<EOF
import pandas as pd
src, out = "${SRC}", "${TMP}/data"
for s, n_mr, n_ct in (("train", 8, 6), ("val", 6, 4), ("test", 4, 4)):
    d = pd.read_csv(f"{src}/{s}.csv", low_memory=False)
    mr = d[d.modality == "mr"]
    mr = pd.concat([mr[mr.ileum_dwi == 1].head(n_mr // 2), mr[mr.ileum_dwi == 0].head(n_mr - n_mr // 2)])
    pd.concat([mr, d[d.modality == "ct"].head(n_ct)]).to_csv(f"{out}/{s}.csv", index=False)
    print(s, len(mr), "MR +", n_ct, "CT")
EOF
printf "task\touter\trole\tpred_fold\tdata_dir\trun_name\n999\t0\tinner_1\t1\t${TMP}/data\t${RUN}\n" > ${TMP}/registry.tsv

echo "Start dry run | run=${RUN}"
python -u training/train_mil_v21.py \
  --arch v21c --conditioning film --modality both \
  --warm-start "" --no-clinical --mask-ct-dwi \
  --epochs 1 --patience 5 \
  --data-dir ${TMP}/data \
  --run-name ${RUN}
CK=/path/to/data/Phase9_V21/checkpoints/${RUN}
for MOD in mr ct; do
  python -u inference/run_inference_v21.py --ckpt ${CK}/best_model.pt --data-csv ${TMP}/data/test.csv \
    --modality ${MOD} --scaler ${CK}/clinical_scaler.joblib --output ${TMP}/pred_${MOD}.csv
done
python nested_full/check_nested_full.py --registry ${TMP}/registry.tsv --ckpt-only --audit
python nested_full/dryrun_verify.py ${CK}/best_model.pt ${TMP}/data/test.csv
# negative control: the gate must FAIL a model whose training data contains its outer fold
printf "task\touter\trole\tpred_fold\tdata_dir\trun_name\n5\t0\tinner_1\t1\t/path/to/data/Phase9_V21/data_clean_cd_cv5/fold_1\tx\n" > ${TMP}/bad.tsv
if python nested_full/check_nested_full.py --registry ${TMP}/bad.tsv > ${TMP}/bad.log 2>&1; then
  echo "NEGATIVE CONTROL: gate PASSED a leaking model -> BROKEN"; exit 1
else
  echo "NEGATIVE CONTROL: gate FAILED the leaking model as expected"; grep "task" ${TMP}/bad.log
fi
echo "=== dry run done $(date) ==="
