#!/usr/bin/env python
"""build_outcomes_v3.py - v2 tables + prior-event flags filled for EVERY exam (2026-10-06).

In v1/v2 the had_{surgery,steroid_dep,biologic_switch}_before flags are set only for exams with a linked
clinical record (has_clinical = 1); every other exam (CT, and MR without a clinical record) carries 0 even
when the registry shows the event before the scan. v3 sets each flag from time_to_X.0 < 0 in
epiirn_v0.0.7.db for all exams (information available at the time of the scan). Everything else, including
events, durations, has_clinical and the remaining clinical values, is identical to v2.

Reads clean_cd/v2_outcomes/{phase2_survival_cd_from_master_v2,master_clean_cd_v2}.csv (read-only on the DB);
writes clean_cd/v3_outcomes/{phase2_survival_cd_from_master_v3,master_clean_cd_v3}.csv + summary json.
"""
import json, os, sqlite3
import pandas as pd

C = "/path/to/data/Phase9_V21/clean_cd"
V2, V3 = f"{C}/v2_outcomes", f"{C}/v3_outcomes"
DB = "/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db"
FLAGS = {"had_surgery_before": "1", "had_steroid_dep_before": "2", "had_biologic_switch_before": "3"}

o = pd.read_sql("SELECT accession_number, " + ", ".join(f'"time_to_{k}.0" t{k}' for k in FLAGS.values()) + " FROM outcomes",
                sqlite3.connect(f"file:{DB}?mode=ro", uri=True))
for k in FLAGS.values():
    o[f"t{k}"] = pd.to_numeric(o[f"t{k}"], errors="coerce")
o = o.set_index("accession_number")
os.makedirs(V3, exist_ok=True)
summary = {}
for name in ("phase2_survival_cd_from_master", "master_clean_cd"):
    d = pd.read_csv(f"{V2}/{name}_v2.csv", low_memory=False)
    inn = d.accession_number.isin(o.index)
    summ = {"rows": int(len(d)), "linked": int(inn.sum())}
    for flag, k in FLAGS.items():
        if flag not in d.columns:
            continue
        new = (d.accession_number.map(o[f"t{k}"]) < 0).astype(float)
        old = pd.to_numeric(d[flag], errors="coerce").fillna(0)
        assert not ((old == 1) & (new == 0) & inn).any(), f"{name}: a v2 flag=1 row has no prior event in the DB"
        d.loc[inn, flag] = new[inn]
        summ[flag] = {"v2": int((old == 1).sum()), "v3": int((d[flag] == 1).sum()),
                      "newly_flagged_by_modality": d.loc[inn & (old != 1) & (new == 1), "modality"].value_counts().to_dict()
                      if "modality" in d.columns else None}
    d.to_csv(f"{V3}/{name}_v3.csv", index=False)
    summary[name] = summ
    print(name, json.dumps(summ))
json.dump(summary, open(f"{V3}/build_outcomes_v3_summary.json", "w"), indent=1)
print("WROTE", V3)
