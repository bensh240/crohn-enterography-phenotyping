"""d3_prenested.py - D3 (9 shared findings vs 10) on the EXISTING Stage-1 features. PRE-NESTED, not the final numbers.

Sources (both: Stage 1 warm-started from V20 and fed the 13 clinical inputs, CT DWI head trained on structural 0):
  production : predictions/a2_cd_all.csv (production split model; Stage 2 = shipped 5-fold CV)  -> paper v3 0.764
  nested_cf  : predictions/nestedcv_cd/fold_k (the submitted "nested" = global cross-fitting)    -> paper v3 0.756
Stage 2 = production recipe (stage2_common.py) on the shipped fold column; v3 outcomes.
Feature sets: imaging10 / imaging9, combined10 (10 + 13 clinical) / combined9 (9 + 13), clinical (13).
Paired patient-clustered bootstrap deltas on identical rows.

Argus01, crohn_vlm, CPU (~10 min):  CROHN_OUTCOMES_VERSION=v3 python nested_full/d3_prenested.py
Writes clean_cd/v3_outcomes[/cohort]/d3_prenested_9v10.json (refuses to overwrite).
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_common import (SYN, OUT_DIR, OUTCOMES_VERSION, COHORT, P10, P9, C, OUTCOMES, load_surv,  # noqa: E402
                           design, outcome_arrays, fit_predict, summarize, paired_delta)

warnings.filterwarnings("ignore")
OUT = f"{OUT_DIR}/d3_prenested_9v10.json"
if os.path.exists(OUT) and os.environ.get("NFULL_OVERWRITE") != "1":
    sys.exit(f"REFUSE: {OUT} exists")


def source(name):
    if name == "production":
        v = pd.read_csv(f"{SYN}/predictions/a2_cd_all.csv")
    else:
        v = pd.concat([pd.read_csv(f"{SYN}/predictions/nestedcv_cd/fold_{k}/a2_{m}_test.csv")
                       for k in range(5) for m in ("mr", "ct")])
    v["accession_number"] = v["accession_number"].astype(str)
    return v[["accession_number"] + P10].drop_duplicates("accession_number")


FS = {"imaging10": P10, "imaging9": P9, "combined10": P10 + C, "combined9": P9 + C, "clinical": C}
PAIRS = [("combined9", "combined10"), ("imaging9", "imaging10"), ("combined9", "clinical"), ("combined10", "clinical")]
raw = load_surv()
res = {"config": {"label": "PRE-NESTED (existing Stage-1 features; V20 warm start, clinical input to Stage 1)",
                  "outcomes_version": OUTCOMES_VERSION, "cohort": COHORT,
                  "stage2": "production Coxnet recipe, shipped fold column, NaN->0, per-fold z-score",
                  "bootstrap": "1000 patient-clustered resamples, RandomState(42) per estimate"}}
for src in ("production", "nested_cf"):
    d = raw.merge(source(src), on="accession_number", how="inner").reset_index(drop=True)
    res[src] = {"n_rows": int(len(d)), "n_survival_table": int(len(raw))}
    print(f"[{src}] {len(d)} / {len(raw)} survival rows with Stage-1 features", flush=True)
    for o in OUTCOMES:
        e, t = outcome_arrays(d, o)
        ok = np.isfinite(t) & (t > 0)
        sub = d.loc[ok].reset_index(drop=True); e, t = e[ok], t[ok]
        pid = sub.patient_id.astype(str).to_numpy(); mod = sub.modality.to_numpy(); fold = sub["fold"].astype(int).to_numpy()
        risks, out = {}, {}
        for fs, cols in FS.items():
            X = design(sub, cols); r = np.full(len(X), np.nan); nnz = []
            for k in sorted(np.unique(fold)):
                tr, te = fold != k, fold == k
                r[te], nz, _ = fit_predict(X[tr], e[tr], t[tr], X[te]); nnz.append(nz)
            risks[fs] = r
            out[fs] = summarize(e, t, r, pid, mod, fold); out[fs]["nnz_per_fold"] = nnz
        out["paired"] = {}
        for a, b in PAIRS:
            out["paired"][f"{a}_minus_{b}"] = {"all": paired_delta(e, t, risks[a], risks[b], pid)}
            for m in ("mr", "ct"):
                s = mod == m
                out["paired"][f"{a}_minus_{b}"][m] = paired_delta(e[s], t[s], risks[a][s], risks[b][s], pid[s])
        res[src][o] = out
        p = out["paired"]["combined9_minus_combined10"]["all"]
        print(f"  {o:9s} comb10 {out['combined10']['pooled']:.4f} | comb9 {out['combined9']['pooled']:.4f} "
              f"{out['combined9']['ci']} | delta {p['delta']:+.4f} {p['ci']} | img10 {out['imaging10']['pooled']:.4f} "
              f"img9 {out['imaging9']['pooled']:.4f} | clin {out['clinical']['pooled']:.4f} | "
              f"CT comb10 {out['combined10']['ct']['pooled']:.4f} comb9 {out['combined9']['ct']['pooled']:.4f}", flush=True)
json.dump(res, open(OUT, "w"), indent=2)
print("WROTE ->", OUT)
