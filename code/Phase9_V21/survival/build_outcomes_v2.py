#!/usr/bin/env python
"""build_outcomes_v2.py - corrected Stage-2 outcome labels (2026-10-05).

Two fixes to the published (v1) survival tables, nothing else changes (same rows, folds,
features, prior-event flags):

1. EVENT. v1 took the event from `time_to_X.0` (years from the scan to the patient's FIRST-EVER
   event), so any patient whose first event preceded the scan was forced to event = 0 even when
   a further event followed the scan. v2 takes the event from `time_to_X.1` (years from the scan
   to the first event AFTER the scan; never negative, equals .0 whenever .0 > 0).
   Prior-event flags (had_*_before, from .0 < 0) are unchanged.

2. CENSORING. v1 censored every non-event row at exactly 10 years. v2 censors at the earliest of
   the common data cutoff (CUTOFF, end of medication data; prevalence_june_2024), death
   (Time_to_death) and the 10-year horizon. Surgeries after CUTOFF (the surgery registry runs
   later, with incomplete ascertainment) are censored at CUTOFF so all three outcomes share one
   follow-up window.

Outcome source: `outcomes` of epiirn_v0.0.7.db, the only DB that also carries the CT rows; for
every accession present in both, all time_to_* and Time_to_death values are identical to the
canonical epiirn_150626.db (asserted below). Read-only on both DBs; writes only to OUT.

Outputs (OUT = clean_cd/v2_outcomes):
  phase2_survival_cd_from_master_v2.csv   v1 table with event_/duration_ replaced (v1 kept as *_v1)
  master_clean_cd_v2.csv                  same replacement on the master table (Table 1)
  build_outcomes_v2_summary.json          counts before/after per outcome and modality
"""
import json, os, sqlite3
import numpy as np, pandas as pd

ROOT = "/path/to/data/Phase9_V21"
CLEAN = f"{ROOT}/clean_cd"
OUT = f"{CLEAN}/v2_outcomes"
DB_ALL = "/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db"
DB_CANON = "/path/to/registry_db/epiirn_150626.db"
CUTOFF = pd.Timestamp("2024-06-30", tz="UTC")
HORIZON = 10.0
OUTCOMES = {"surgery": "1", "steroid": "2", "biologic": "3"}
TCOLS = [f"time_to_{k}.{j}" for k in "123" for j in "01"] + ["Time_to_death"]


def load(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    o = pd.read_sql("SELECT accession_number, date, " + ", ".join(f'"{c}"' for c in TCOLS) + " FROM outcomes", con)
    for c in TCOLS:
        o[c] = pd.to_numeric(o[c], errors="coerce")
    o["scan_dt"] = pd.to_datetime(o["date"], errors="coerce", utc=True)
    assert o.accession_number.is_unique and o.scan_dt.notna().all()
    return o


o_all, o_can = load(DB_ALL), load(DB_CANON)
both = o_can.merge(o_all, on="accession_number", suffixes=("_c", "_a"))
for c in TCOLS:
    assert np.allclose(both[c + "_c"], both[c + "_a"], equal_nan=True), f"{c} differs between DBs"
assert (both.scan_dt_c.dt.date == both.scan_dt_a.dt.date).all(), "scan dates differ between DBs"


def relabel(df, tag):
    d = df.merge(o_all.drop(columns="date"), on="accession_number", how="left")
    linked = d["time_to_1.0"].notna() | d["time_to_1.1"].notna() | d.accession_number.isin(o_all.accession_number)
    fu_cut = (CUTOFF - d.scan_dt).dt.days / 365.25
    end = np.minimum(fu_cut, HORIZON)
    death = d.Time_to_death.where(d.Time_to_death > 0)
    end = np.where(death.notna() & (death < end), death, end)
    summ = {"rows": int(len(d)), "linked": int(linked.sum())}
    for oc, k in OUTCOMES.items():
        e_col, t_col = f"event_{oc}", f"duration_{oc}"
        if e_col not in d.columns:
            continue
        d[f"{e_col}_v1"], d[f"{t_col}_v1"] = d[e_col], d[t_col]
        t1 = d[f"time_to_{k}.1"]
        ev = linked & t1.notna() & (t1 > 0) & (t1 <= end)
        d.loc[linked, e_col] = ev[linked].astype(int)
        d.loc[linked, t_col] = np.where(ev, t1, end)[linked.to_numpy()]
        v1 = pd.to_numeric(d[f"{e_col}_v1"], errors="coerce").fillna(0).astype(int)
        repeat = linked & (d[f"time_to_{k}.0"] < 0) & ev
        summ[oc] = {
            "events_v1": int(v1[linked].sum()), "events_v2": int(d.loc[linked, e_col].sum()),
            "added_repeat_events": int(repeat.sum()),
            "dropped_after_cutoff_or_death": int((linked & t1.notna() & (t1 > 0) & ~ev).sum()),
            "events_v2_by_modality": {m: int(d.loc[linked & (d.modality == m), e_col].sum()) for m in d.modality.dropna().unique()},
            "median_followup_nonevent_v2": float(np.median(d.loc[linked & (d[e_col] == 0), t_col])) if (linked & (d[e_col] == 0)).any() else None,
        }
    summ["censored_at_death"] = int((linked & death.notna() & (death < np.minimum(fu_cut, HORIZON))).sum())
    summ["median_followup_to_cutoff_or_death"] = float(np.median(end[linked.to_numpy()]))
    keep = list(df.columns) + [c for c in d.columns if c.endswith("_v1") and c not in df.columns]
    print(tag, json.dumps(summ, indent=1))
    return d[keep], summ


os.makedirs(OUT, exist_ok=True)
surv1 = pd.read_csv(f"{CLEAN}/phase2_survival_cd_from_master.csv", low_memory=False)
surv2, s_surv = relabel(surv1, "survival")
assert len(surv2) == len(surv1) and (surv2.accession_number.values == surv1.accession_number.values).all()
assert s_surv["linked"] == len(surv1), "every survival row must have an outcomes record"
surv2.to_csv(f"{OUT}/phase2_survival_cd_from_master_v2.csv", index=False)

master1 = pd.read_csv(f"{CLEAN}/master_clean_cd.csv", low_memory=False)
m_in = master1.accession_number.isin(surv1.accession_number)
master2 = master1.copy()
cols = [c for oc in OUTCOMES for c in (f"event_{oc}", f"duration_{oc}") if c in master1.columns]
if cols:
    repl = surv2.set_index("accession_number")[cols]
    for c in cols:
        master2[f"{c}_v1"] = master1[c]
        master2.loc[m_in, c] = master2.loc[m_in, "accession_number"].map(repl[c]).to_numpy()
master2.to_csv(f"{OUT}/master_clean_cd_v2.csv", index=False)

json.dump({"cutoff": str(CUTOFF.date()), "horizon_years": HORIZON, "outcome_db": DB_ALL,
           "canonical_db_identity_checked": DB_CANON, "survival": s_surv,
           "master_rows_relabelled": int(m_in.sum()), "master_event_cols": cols},
          open(f"{OUT}/build_outcomes_v2_summary.json", "w"), indent=1)
print("WROTE", OUT)
