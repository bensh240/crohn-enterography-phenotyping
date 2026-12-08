#!/bin/bash
# Assembly test of nested_full_stage2.py BEFORE the real models exist: fake "nested" predictions where every model
# (k, j) is replaced by the submitted cross-fit fold-j model and outer k by cross-fit fold k. The nested design then
# collapses to the cross-fit, so combined10 must equal ref_nested_cf_combined10 exactly (paper v3 0.756), and the
# MR/CT/fold structure must match. Writes only ~/tmp_nfull_fake/.
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate crohn_vlm
SYN=/path/to/data/Phase9_V21
F=~/tmp_nfull_fake; rm -rf $F
for k in 0 1 2 3 4; do
  mkdir -p $F/outer_$k
  for m in mr ct; do
    cp $SYN/predictions/nestedcv_cd/fold_$k/a2_${m}_test.csv $F/outer_$k/outer_$m.csv
    for j in 0 1 2 3 4; do [ $j -eq $k ] || cp $SYN/predictions/nestedcv_cd/fold_$j/a2_${m}_test.csv $F/outer_$k/inner_${j}_$m.csv; done
  done
done
cd /path/to/code/Phase9_V21
CROHN_OUTCOMES_VERSION=v3 NFULL_PRED_ROOT=$F OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= python -u nested_full/nested_full_stage2.py
python - <<PY
import json
r = json.load(open("$F/TEST_stage2.json"))
ok = True
for o in ("surgery", "steroid", "biologic"):
    a, b = r[o]["combined10"]["pooled"], r[o]["ref_nested_cf_combined10"]["pooled"]
    a9, b9 = r[o]["combined9"]["pooled"], r[o]["ref_nested_cf_combined9"]["pooled"] if "ref_nested_cf_combined9" in r[o] else None
    print(o, "nested-assembly combined10", round(a, 6), "| cross-fit reference", round(b, 6), "| combined9", round(a9, 6), b9 and round(b9, 6))
    ok &= abs(a - b) < 1e-12 and (b9 is None or abs(a9 - b9) < 1e-12)
print("ASSEMBLY TEST:", "PASS" if ok else "FAIL")
PY
