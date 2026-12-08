"""prediag_check.py - examinations imaged before the registry diagnosis date (28 Oct 2026). Read-only, prints JSON.

The at-diagnosis covariates (age at diagnosis, Charlson index at diagnosis, disease-activity cluster at diagnosis,
diagnostic delay, time from diagnosis) are determined after the scan when the scan precedes diagnosis
(Time_to_index = diagnosis date - scan date > 0). Discrimination of the stored fully nested OOF risk with and without
these examinations; no refit. Gate: pooled C on all examinations = nested_full_img_stage2.json (< 1e-9).

  CROHN_OUTCOMES_VERSION=v3 python revision_extra/prediag_check.py      (argus01, CPU, seconds)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nested_full"))
from stage2_common import OUT_DIR, COHORT, OUTCOMES_VERSION, PRED_ROOT, load_surv, outcome_arrays, cidx, oof_csv  # noqa: E402

assert OUTCOMES_VERSION == "v3" and COHORT in ("all", "labfix")
raw = load_surv().reset_index(drop=True)
oof = pd.read_csv(oof_csv())
assert (oof.accession_number.astype(str).to_numpy() == raw.accession_number.to_numpy()).all()
REF = json.load(open(f"{OUT_DIR}/nested_full_img_stage2.json"))
tti = pd.to_numeric(raw.Time_to_index, errors="coerce").to_numpy()
mod = raw.modality.astype(str).str.lower().str[:2].to_numpy()
clin = (pd.to_numeric(raw.has_clinical, errors="coerce") == 1).to_numpy()
pre = np.nan_to_num(tti, nan=0.0) > 0

res = {"n": int(len(raw)), "pre_diagnosis": {"all": int(pre.sum()), "mr": int((pre & (mod == "mr")).sum()),
                                             "ct": int((pre & (mod == "ct")).sum()),
                                             "mr_with_clinical": int((pre & (mod == "mr") & clin).sum())}}
for o in ("surgery", "steroid", "biologic"):
    e, t = outcome_arrays(raw, o)
    ok = np.isfinite(t) & (t > 0)
    res[o] = {"events_pre_diagnosis": int(e[ok & pre].sum())}
    for fs in ("combined9", "clinical"):
        r = oof[f"risk_{o}_{fs}"].to_numpy()
        c_all = cidx(e[ok], t[ok], r[ok])
        assert abs(c_all - REF[o][fs]["pooled"]) < 1e-9, (o, fs, c_all, REF[o][fs]["pooled"])
        sub = {}
        for name, m in (("all", ok), ("excl_pre", ok & ~pre), ("mr", ok & (mod == "mr")),
                        ("mr_excl_pre", ok & (mod == "mr") & ~pre), ("pre_only", ok & pre)):
            sub[name] = {"n": int(m.sum()), "events": int(e[m].sum()), "c": float(cidx(e[m], t[m], r[m]))}
        res[o][fs] = sub
print(json.dumps(res, indent=1))
