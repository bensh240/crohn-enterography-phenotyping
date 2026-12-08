#!/bin/bash
# 11 Nov 2026: Stage-2 analyses with the ENRICHED clinical model as primary (S2_PRIMARY=enriched, stage2_common.py):
# "clinical" = 13 registry variables + 96 laboratory / medication columns, "combined9" = 9 findings + those 109.
# Stage 1 is unchanged (no training): every task reuses the stored nested / held-out Stage-1 predictions.
# Outputs: clean_cd/v3_outcomes[/cohort]/enriched_primary/ and predictions/nested_full_img/enriched_primary/;
# every script refuses to overwrite. CPU only (Coxnet, RSF, bootstrap); argus04.
#   sbatch --export=ALL,TASK=s2_all          submit_enriched_primary.sh
#   sbatch --export=ALL,TASK=s2_cohorts      submit_enriched_primary.sh
#   sbatch --export=ALL,TASK=heldout,EXP=loco_A ...    (loco_A loco_B loco_C out_3T ct_GE ct_PHILIPS)
#   sbatch --export=ALL,TASK=prod | cpu | extra4 | extra | extra2 | extra3 | rsf | refits | a21 | a5 | variants | prediag | figs | labelset | s22
#SBATCH --job-name=enr_primary
#SBATCH --output=/path/to/code/Phase9_V21/logs/enr_%x_%j.out
#SBATCH --error=/path/to/code/Phase9_V21/logs/enr_%x_%j.err
#SBATCH --partition=normal
#SBATCH --nodelist=argus04
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
set -euo pipefail
: "${TASK:?}"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
COH=${COH:-labfix}       # labfix = laboratory window corrected for scans before diagnosis (build_labfix_tables.py); all = as stored
SFX=$([ "$COH" = "labfix" ] && echo "_labfix" || echo "")
export CROHN_OUTCOMES_VERSION=v3 S2_PRIMARY=enriched CROHN_COHORT=$COH OMP_NUM_THREADS=4 NFULL_N_JOBS=12 CUDA_VISIBLE_DEVICES=""
cd /path/to/code/Phase9_V21
echo "== $TASK ${EXP:-} on $(hostname) $(date) S2_PRIMARY=$S2_PRIMARY CROHN_COHORT=$CROHN_COHORT"
case "$TASK" in
  s2_all)     python -u nested_full/nested_full_stage2.py ;;
  s2_cohorts) for C2 in no_prior_surgery no_prior_steroid no_prior_biologic; do
                echo "===== cohort ${C2}${SFX} $(date)"; CROHN_COHORT=${C2}${SFX} python -u nested_full/nested_full_stage2.py; done ;;
  heldout)    python -u heldout_full/heldout_stage2.py --exp "${EXP:?}" ;;
  prod)       python -u heldout_full/prod_seeds_eval.py ;;
  cpu)        python -u nested_full/cpu_analyses.py --only A4,A8,A9,A10,A13,A18,A19,A20 ;;
  extra4)     python -u revision_extra/cpu_extra4.py --only A42,A43,A44,A45 ;;
  extra)      python -u revision_extra/cpu_extra.py --only A7,A21 ;;
  extra2)     python -u revision_extra/cpu_extra2.py --only A23,A24,A26 ;;
  extra3)     python -u revision_extra/cpu_extra3.py --only A35 --procs 12 ;;
  rsf)        python -u revision_extra/heldout_rsf.py ;;
  refits)     python -u nested_full/cpu_analyses.py --only A5,A6,A6E ;;
  a21)        python -u revision_extra/cpu_extra.py --only A21 ;;
  variants)   python -u revision_extra/eval_variants.py --exp a15 && python -u revision_extra/eval_variants.py --exp a16 ;;
  prediag)    set -o noclobber; python -u revision_extra/prediag_check.py > /path/to/data/Phase9_V21/clean_cd/v3_outcomes/${COH}/enriched_primary/prediag_check.json ;;
  figs)       python -u revision_extra/fig_r1_inputs.py && python -u revision_extra/case_series_nested.py && python -u revision_extra/fig_r1_extra.py ;;
  labelset)   python -u revision_extra/label_set_sensitivity_enr.py && CROHN_COHORT=no_prior_steroid${SFX} python -u revision_extra/label_set_sensitivity_enr.py ;;
  s22)        python -u revision_extra/heldout_vs_nested.py ;;
  a5)         cd /path/to/data/Phase9_V21/revision_extra/r2_audit && NFULL_N_JOBS=1 python -u a5_nnunet_sensitivity_enr.py ;;
  *) echo "unknown TASK $TASK"; exit 2 ;;
esac
echo "===== $TASK DONE $(date)"
