#!/usr/bin/env python
"""make_no_prior_subsets.py - v2 tables restricted to exams WITHOUT a prior event (2026-10-05).

For each outcome X, drop every exam whose patient had X before the scan (time_to_X.0 < 0 in
epiirn_v0.0.7.db, which also covers CT; this is broader than the had_X_before flag, which is 0
whenever has_clinical = 0). Each outcome is analysed on its own subset ("each own prior event"):
  v2_outcomes/no_prior_surgery/   -> use the surgery results
  v2_outcomes/no_prior_steroid/   -> use the steroid results
  v2_outcomes/no_prior_biologic/  -> use the biologic results
Each folder gets phase2_survival_cd_from_master_v2.csv and master_clean_cd_v2.csv (master rows of the
dropped accessions removed). Run the Stage-2 scripts with CROHN_COHORT=<folder name>.
Read-only on the DB; writes only inside v2_outcomes/.
"""
import json, os, sqlite3
import pandas as pd

import os as _os
VER = _os.environ.get("CROHN_OUTCOMES_VERSION", "v3")
V2 = f"/path/to/data/Phase9_V21/clean_cd/{VER}_outcomes"
DB = "/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db"
CODES = {"surgery": "1", "steroid": "2", "biologic": "3"}

surv = pd.read_csv(f"{V2}/phase2_survival_cd_from_master_{VER}.csv", low_memory=False)
master = pd.read_csv(f"{V2}/master_clean_cd_{VER}.csv", low_memory=False)
o = pd.read_sql("SELECT accession_number, " + ", ".join(f'"time_to_{k}.0" t{k}' for k in CODES.values()) + " FROM outcomes",
                sqlite3.connect(f"file:{DB}?mode=ro", uri=True))
for k in CODES.values():
    o[f"t{k}"] = pd.to_numeric(o[f"t{k}"], errors="coerce")
summary = {}
for oc, k in CODES.items():
    prior = set(o.loc[o[f"t{k}"] < 0, "accession_number"])
    s = surv[~surv.accession_number.isin(prior)]
    m = master[~master.accession_number.isin(prior)]
    out = f"{V2}/no_prior_{oc}"
    os.makedirs(out, exist_ok=True)
    s.to_csv(f"{out}/phase2_survival_cd_from_master_{VER}.csv", index=False)
    m.to_csv(f"{out}/master_clean_cd_{VER}.csv", index=False)
    summary[oc] = {"dropped_exams": int(len(surv) - len(s)), "n": int(len(s)), "patients": int(s.patient_id.nunique()),
                   "events": int(s[f"event_{oc}"].sum()), "by_modality": s.modality.value_counts().to_dict(),
                   "flag_still_1": int((s[f"had_{'surgery' if oc == 'surgery' else ('steroid_dep' if oc == 'steroid' else 'biologic_switch')}_before"] == 1).sum())}
    print(oc, summary[oc])
json.dump(summary, open(f"{V2}/no_prior_subsets_summary.json", "w"), indent=1)
