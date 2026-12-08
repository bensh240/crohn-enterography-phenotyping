"""A2c: same-day events that the Stage-2 table cannot show. build_outcomes_v2.py sets event = (time_to_X.1 > 0 and
<= end), and had_X_before = time_to_X.0 < 0, so an event on the scan day (time = 0) is neither an event nor a prior
flag. Counts, for the 5,148 Stage-2 accessions, the registry values (epiirn_v0.0.7.db outcomes, the outcome source of
v2/v3) with time_to_X.1 == 0, time_to_X.0 == 0, and |.| < 1 day, and their Stage-2 coding. READ-ONLY."""
import json

import numpy as np
import pandas as pd

from common import STAGE2, ro, write_json

DB_ALL = "/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db"
K = {"surgery": "1", "steroid": "2", "biologic": "3"}
d = pd.read_csv(STAGE2, low_memory=False)
d["accession_number"] = d.accession_number.astype(str)
con = ro(DB_ALL)
o = pd.read_sql_query("SELECT accession_number, " + ", ".join(f'"time_to_{k}.{j}" AS t{k}_{j}' for k in "123" for j in "01")
                      + " FROM outcomes", con)
con.close()
o["accession_number"] = o.accession_number.astype(str)
ndup = int(o.accession_number.duplicated().sum())
o = o.drop_duplicates("accession_number")
x = d.merge(o, on="accession_number", how="left", validate="one_to_one")
DAY = 1 / 365.25
res = {"db": DB_ALL, "n_stage2": int(len(d)), "n_linked": int(x.t1_0.notna().sum() | 0), "outcomes_dup_accessions": ndup}
res["n_linked"] = int(x[[f"t{k}_{j}" for k in "123" for j in "01"]].notna().any(axis=1).sum())
for oc, k in K.items():
    t0 = pd.to_numeric(x[f"t{k}_0"], errors="coerce"); t1 = pd.to_numeric(x[f"t{k}_1"], errors="coerce")
    ev = pd.to_numeric(x[f"event_{oc}"], errors="coerce").fillna(0).astype(int)
    hb = pd.to_numeric(x[f"had_{ {'surgery': 'surgery', 'steroid': 'steroid_dep', 'biologic': 'biologic_switch'}[oc] }_before"],
                       errors="coerce").fillna(0).astype(int)
    r = {"t1_eq_0": int((t1 == 0).sum()), "t1_lt_0": int((t1 < 0).sum()), "t1_abs_lt_1day": int((t1.abs() < DAY * 0.5).sum()),
         "t0_eq_0": int((t0 == 0).sum()), "t0_abs_lt_1day": int((t0.abs() < DAY * 0.5).sum()),
         "t1_min_positive_days": float(t1[t1 > 0].min() * 365.25) if (t1 > 0).any() else None}
    z = (t1 == 0) | (t0 == 0)
    r["sameday_rows_stage2_coding"] = {"event_1": int(ev[z].sum()), "had_before_1": int(hb[z].sum()),
                                       "neither": int(((ev == 0) & (hb == 0) & z).sum()),
                                       "patients": int(x.loc[z, "patient_id"].nunique()),
                                       "by_modality": {m: int((z & (x.modality == m)).sum()) for m in ("mr", "ct")}}
    res[oc] = r
print(json.dumps(res, indent=1))
write_json("a2c_sameday_upstream.json", res)
