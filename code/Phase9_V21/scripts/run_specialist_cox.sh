#!/bin/bash
# Run after job 15303 (B-CT inference) completes successfully.
# Builds the "specialists hybrid" survival CSV (B-MR for MR studies + B-CT for CT
# studies) and fits the per-modality Cox model for apples-to-apples vs A2.
set -euo pipefail

PRED_BMR=/path/to/data/Phase9_V21/predictions/v21bmr_mr_all.csv
PRED_BCT=/path/to/data/Phase9_V21/predictions/bct_ct_all.csv
DB=/path/to/registry_db/epiirn_v0.0.7.db
SURV=/path/to/data/Phase9_V21/survival/survival_specialists.csv
COX=/path/to/code/Phase9_V21/results/cox_specialists.json

source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm

echo "=== Step 1: build survival CSV (specialists hybrid) ==="
python /path/to/code/Phase9_V21/survival/build_survival_v07.py \
  --preds-mr $PRED_BMR \
  --preds-ct $PRED_BCT \
  --db       $DB \
  --output   $SURV

echo
echo "=== Step 2: fit Cox on specialists hybrid ==="
python /path/to/code/Phase9_V21/survival/fit_unified_cox.py \
  --survival-csv $SURV \
  --output       $COX

echo
echo "=== Step 3: summary ==="
python3 -c "
import json
d = json.load(open('$COX'))
print('Outcomes:', list(d.keys()))
for o in d:
    print(); print('---', o, '---')
    for mode in ['combined','imaging_only','clinical_only']:
        if mode in d[o]:
            for cohort in ['combined','mr_only','ct_only']:
                if cohort in d[o][mode]:
                    v = d[o][mode][cohort]
                    print(f'  {mode:14s} | {cohort:8s} | C = {v[\"mean_cindex\"]:.3f} +/- {v[\"std_cindex\"]:.3f}  (n={v[\"n_samples\"]}, events={v[\"n_events\"]})')
"
