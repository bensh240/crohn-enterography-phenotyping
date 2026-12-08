"""A2: event times <= 0 / == 0 / < 1 day and early surgery windows in the exact Stage-2 table (v3, all).
Durations are stored in YEARS (max 10); days = years * 365.25. READ-ONLY."""
import json

import numpy as np
import pandas as pd

from common import STAGE2, write_json

d = pd.read_csv(STAGE2, low_memory=False)
assert len(d) == 5148, len(d)
DAY = 1 / 365.25
res = {"table": STAGE2, "n_rows": int(len(d)), "n_patients": int(d.patient_id.nunique()), "unit": "years in table; days = *365.25"}
for o in ("surgery", "steroid", "biologic"):
    e = pd.to_numeric(d[f"event_{o}"], errors="coerce").fillna(0).astype(bool).to_numpy()
    t = pd.to_numeric(d[f"duration_{o}"], errors="coerce").to_numpy(float)
    te = t[e]
    r = {"events": int(e.sum()), "nan_duration_rows": int(np.isnan(t).sum()),
         "events_t_le_0": int((te <= 0).sum()), "events_t_eq_0": int((te == 0).sum()),
         "events_t_lt_0": int((te < 0).sum()), "events_t_lt_1day": int((te < DAY).sum()),
         "events_t_le_1day": int((te <= DAY + 1e-9).sum()),
         "min_event_time_years": float(np.nanmin(te)), "min_event_time_days": float(np.nanmin(te) * 365.25),
         "all_rows_t_le_0": int((t <= 0).sum()),
         "rows_used_by_stage2_(finite,t>0)": int((np.isfinite(t) & (t > 0)).sum()),
         "events_used_by_stage2": int((e & np.isfinite(t) & (t > 0)).sum()),
         "smallest_5_event_times_days": sorted((te * 365.25).round(2).tolist())[:5]}
    for w in (1, 7, 30, 90, 180, 365):
        r[f"events_within_{w}d"] = int((te <= w * DAY + 1e-9).sum())
    r["by_modality"] = {m: {"events": int(e[(d.modality == m).to_numpy()].sum()),
                            "events_le_0": int((e & (t <= 0) & (d.modality == m).to_numpy()).sum()),
                            "events_within_90d": int((e & (t <= 90 * DAY + 1e-9) & (d.modality == m).to_numpy()).sum())}
                        for m in ("mr", "ct")}
    res[o] = r
print(json.dumps(res, indent=1))
write_json("a2_event_times.json", res)
