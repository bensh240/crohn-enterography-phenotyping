"""A4: examinations imaged before the registry diagnosis date in the exact Stage-2 table, and which of the 13 clinical
inputs are defined at diagnosis (patient-constant) vs at the scan (vary between a patient's scans). No refit. READ-ONLY.
Pre-diagnosis rule as revision_extra/prediag_check.py: Time_to_index (years, diagnosis date - scan date) > 0, NaN -> 0."""
import json

import numpy as np
import pandas as pd

from common import STAGE2, pid, ro, write_json

CLIN = ["Time_to_index", "age_at_diagnosis", "CCI_at_diagnosis", "disease_activity_5", "SES_points",
        "diagnostic_delay", "had_surgery_before", "had_steroid_dep_before", "had_biologic_switch_before",
        "had_EIM_before", "had_perianal_before", "sex", "has_clinical"]
d = pd.read_csv(STAGE2, low_memory=False)
d["accession_number"] = d.accession_number.astype(str); d["patient_id"] = pid(d.patient_id)
assert len(d) == 5148
tti = pd.to_numeric(d.Time_to_index, errors="coerce")
mod = d.modality.astype(str).str.lower().str[:2]
clin = pd.to_numeric(d.has_clinical, errors="coerce") == 1
pre = tti.fillna(0) > 0
res = {"n_rows": int(len(d)), "n_patients": int(d.patient_id.nunique()),
       "pre_diagnosis": {"all": int(pre.sum()), "mr": int((pre & (mod == "mr")).sum()), "ct": int((pre & (mod == "ct")).sum()),
                         "mr_with_clinical": int((pre & (mod == "mr") & clin).sum()),
                         "patients": int(d.loc[pre, "patient_id"].nunique()),
                         "years_before_dx_median": float(tti[pre].median()), "years_before_dx_max": float(tti[pre].max()),
                         "within_30d": int((pre & (tti <= 30 / 365.25)).sum()), "within_1y": int((pre & (tti <= 1)).sum())},
       "Time_to_index_eq_0": {"mr": int(((tti == 0) & (mod == "mr")).sum()), "ct": int(((tti == 0) & (mod == "ct")).sum())},
       "Time_to_index_nan": int(tti.isna().sum()),
       "has_clinical_by_modality": {m: int(clin[mod == m].sum()) for m in ("mr", "ct")}}
# within-patient constancy of each clinical input among patients with >= 2 Stage-2 exams that have clinical data
multi = d[clin].groupby("patient_id").filter(lambda g: len(g) >= 2)
const = {}
for c in CLIN:
    v = pd.to_numeric(multi[c], errors="coerce").round(4)
    nun = v.groupby(multi.patient_id).nunique(dropna=False)
    const[c] = {"patients_multi": int(len(nun)), "patients_varying": int((nun > 1).sum()),
                "non_null_pct_all_rows": round(100 * float(pd.to_numeric(d[c], errors="coerce").notna().mean()), 1),
                "pre_dx_rows_nonzero": int((pd.to_numeric(d.loc[pre, c], errors="coerce").fillna(0) != 0).sum())}
res["within_patient_constancy"] = const
# sign check of Time_to_index against the registry: age at scan = -Time_to_DOB (outcomes table) vs age_at_diagnosis - Time_to_index
con = ro()
o = pd.read_sql_query("SELECT accession_number, Time_to_DOB, Time_to_index AS tti_db FROM outcomes", con)
con.close()
o["accession_number"] = o.accession_number.astype(str)
o = o.drop_duplicates("accession_number")
x = d[clin].merge(o, on="accession_number", how="inner")
age_scan = -pd.to_numeric(x.Time_to_DOB, errors="coerce")
pred = pd.to_numeric(x.age_at_diagnosis, errors="coerce") - pd.to_numeric(x.Time_to_index, errors="coerce")
diff = (age_scan - pred).abs()
res["sign_check"] = {"n_joined": int(len(x)), "n_compared": int(diff.notna().sum()),
                     "median_abs_diff_years": float(diff.median()), "pct_within_0.1y": round(100 * float((diff < 0.1).mean()), 1),
                     "tti_equals_db_pct": round(100 * float((pd.to_numeric(x.tti_db, errors="coerce").round(3)
                                                             == pd.to_numeric(x.Time_to_index, errors="coerce").round(3)).mean()), 1)}
print(json.dumps(res, indent=1))
write_json("a4_diagnosis_vars.json", res)
