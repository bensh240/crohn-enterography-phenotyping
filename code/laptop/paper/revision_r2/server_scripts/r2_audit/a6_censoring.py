"""A6: censoring reason of every non-event row in the Stage-2 table (v3, all). The table itself holds only
duration_/event_; the reason is reconstructed with the build_outcomes_v2.py rule from epiirn_v0.0.7.db outcomes
(date = scan date, Time_to_death): end = min((2024-06-30 - scan date) days / 365.25, 10 y, death if 0 < death).
Gate: reconstructed end == stored duration for every non-event row. READ-ONLY."""
import json

import numpy as np
import pandas as pd

from common import STAGE2, ro, write_json

DB_ALL = "/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db"
CUTOFF = pd.Timestamp("2024-06-30", tz="UTC")
d = pd.read_csv(STAGE2, low_memory=False)
d["accession_number"] = d.accession_number.astype(str)
o = pd.read_sql_query('SELECT accession_number, date, Time_to_death, "time_to_1.1" t1, "time_to_2.1" t2, "time_to_3.1" t3 '
                      "FROM outcomes", ro(DB_ALL))
o["accession_number"] = o.accession_number.astype(str)
assert o.accession_number.is_unique
x = d.merge(o, on="accession_number", how="left", validate="one_to_one")
scan = pd.to_datetime(x.date, errors="coerce", utc=True)
assert scan.notna().all()
fu_cut = ((CUTOFF - scan).dt.days / 365.25).to_numpy()
death = pd.to_numeric(x.Time_to_death, errors="coerce").to_numpy()
death = np.where(death > 0, death, np.nan)
end = np.minimum(fu_cut, 10.0)
end = np.where(~np.isnan(death) & (death < end), death, end)
res = {"columns_used": {"stage2_table": ["event_<o>", "duration_<o>", "accession_number", "modality"],
                        "epiirn_v0.0.7.db outcomes": ["date (scan date)", "Time_to_death", "time_to_{1,2,3}.1"]},
       "rule": "build_outcomes_v2.py relabel(): end = min(cutoff 2024-06-30, 10 y, death); non-event duration = end",
       "n_rows": int(len(d)), "deaths_any_time_after_scan": int((~np.isnan(death)).sum())}
for oc, k in (("surgery", "1"), ("steroid", "2"), ("biologic", "3")):
    ev = pd.to_numeric(x[f"event_{oc}"], errors="coerce").fillna(0).astype(int).to_numpy() == 1
    du = pd.to_numeric(x[f"duration_{oc}"], errors="coerce").to_numpy()
    ne = ~ev
    mism = int((np.abs(du[ne] - end[ne]) > 1e-6).sum())
    is_death = ne & ~np.isnan(death) & (death < np.minimum(fu_cut, 10.0))
    is_cap = ne & ~is_death & (10.0 <= fu_cut)
    is_cut = ne & ~is_death & (fu_cut < 10.0)
    t1 = pd.to_numeric(x[f"t{k}"], errors="coerce").to_numpy()
    later = ne & (t1 > 0)                              # registry event exists, but after the censoring time
    r = {"events": int(ev.sum()), "non_events": int(ne.sum()), "gate_mismatch_rows": mism,
         "censored_at_cutoff_2024_06_30": int(is_cut.sum()), "censored_at_death": int(is_death.sum()),
         "censored_at_10y_cap": int(is_cap.sum()),
         "cap_and_cutoff_tie_(fu_cut==10)": int((ne & ~is_death & (np.abs(fu_cut - 10) < 1e-9)).sum()),
         "non_event_with_registry_event_after_censoring": {"at_cutoff": int((later & is_cut).sum()),
                                                           "at_death": int((later & is_death).sum()),
                                                           "at_10y": int((later & is_cap).sum())},
         "median_censoring_time_years": float(np.median(du[ne])),
         "by_modality": {m: {"cutoff": int((is_cut & (x.modality == m).to_numpy()).sum()),
                             "death": int((is_death & (x.modality == m).to_numpy()).sum()),
                             "cap10": int((is_cap & (x.modality == m).to_numpy()).sum())} for m in ("mr", "ct")}}
    assert r["censored_at_cutoff_2024_06_30"] + r["censored_at_death"] + r["censored_at_10y_cap"] == r["non_events"]
    res[oc] = r
print(json.dumps(res, indent=1))
write_json("a6_censoring.json", res)
