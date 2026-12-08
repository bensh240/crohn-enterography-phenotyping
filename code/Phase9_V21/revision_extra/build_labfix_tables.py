"""build_labfix_tables.py (11 Nov 2026) - Stage-2 tables with the laboratory window corrected for scans made BEFORE the
registry diagnosis date.

Problem found in the leakage re-check of the enriched model: build_lab_features.py places the scan in disease quarter
iq = round(-Time_to_index * 4) and takes the laboratory quarters [iq-4, iq-1]. For a scan after diagnosis round(x) is
never beyond the quarter that contains the scan, so the window ends before that quarter (0 violations). For a scan
before diagnosis (x < 0) round(x) can be one quarter later than the scan's quarter (floor(x)), so the window can include
the scan's own quarter, i.e. laboratory results of up to three months after the scan.
Fix: for x < 0 use iq = floor(x); nothing else changes. Rows with x >= 0 are copied byte for byte.
x comes from epiirn_v0.0.7 outcomes.Time_to_index (identical to the Stage-2 table for the 3,588 MRE rows with a record;
the table's value is an imputed 0 for CTE).

Writes (refuses to overwrite) clean_cd/v3_outcomes/<cohort>_labfix/phase2_survival_cd_from_master_v3.csv for the
cohorts all (-> "labfix"), no_prior_surgery, no_prior_steroid, no_prior_biologic, and labfix/labfix_summary.json.
Read-only on every input.   python revision_extra/build_labfix_tables.py      (crohn_vlm, CPU, a few minutes)
"""
import json
import os
import re
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/code/Phase9_V21/survival")
import build_lab_features as B  # noqa: E402  (LABS_CSV, SURV_V09, DB, canon_pid, dicoms_acc2pid)

V3 = "/path/to/data/Phase9_V21/clean_cd/v3_outcomes"
NAME = "phase2_survival_cd_from_master_v3.csv"
COHORTS = {"all": "labfix", "no_prior_surgery": "no_prior_surgery_labfix", "no_prior_steroid": "no_prior_steroid_labfix",
           "no_prior_biologic": "no_prior_biologic_labfix"}
src = lambda c: f"{V3}/{NAME}" if c == "all" else f"{V3}/{c}/{NAME}"
for new in COHORTS.values():
    if os.path.exists(f"{V3}/{new}/{NAME}"):
        sys.exit(f"REFUSE: {V3}/{new}/{NAME} exists")
norm = lambda s: s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

full = pd.read_csv(src("all"), dtype=str, keep_default_na=False)
LAB = [c for c in full.columns if re.match(r"lab_.*_recent_4q_", c)]
assert len(LAB) == 80
con = sqlite3.connect("file:/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db?mode=ro", uri=True)
o = pd.read_sql("select accession_number, Time_to_index from outcomes", con); con.close()
o["acc"] = norm(o.accession_number); o["tti"] = pd.to_numeric(o.Time_to_index, errors="coerce")
tti = o.dropna(subset=["tti"]).drop_duplicates("acc").set_index("acc").tti
full["acc"] = norm(full.accession_number)
t7 = full.acc.map(tti)
assert t7.notna().all(), "scan-to-diagnosis time missing"
rec = full.has_clinical.astype(float).eq(1) & full.modality.eq("mr")
ttab = pd.to_numeric(full.Time_to_index)
MAXDIFF = float((ttab[rec] - t7[rec]).abs().max())
assert MAXDIFF < 0.01, MAXDIFF                      # same value up to rounding (< 4 days) where both exist
x = -np.where(rec, ttab, t7) * 4                    # the table's value where it is real, v0.0.7 elsewhere (CTE, no record)
x = pd.Series(x, index=full.index)
pre = (x < 0).to_numpy()

labs = pd.read_csv(B.LABS_CSV, low_memory=False)
labs["accession_number"] = labs["accession_number"].astype(str)
labs["lab_name"] = labs["lab_name"].astype(str).str.upper().str.strip()
s9 = pd.read_csv(B.SURV_V09); s9["accession_number"] = s9["accession_number"].astype(str)
acc2pid = dict(zip(s9["accession_number"], s9["patient_id"].map(B.canon_pid)))
con = sqlite3.connect(f"file:{B.DB}?mode=ro", uri=True)
missing = [a for a in labs["accession_number"].unique() if a not in acc2pid]
if missing:
    acc2pid.update(B.dicoms_acc2pid(con, missing))
con.close()
labs["pid"] = labs["accession_number"].map(acc2pid); labs = labs.dropna(subset=["pid"])
labs["disease_quarter"] = pd.to_numeric(labs["disease_quarter"], errors="coerce")
idx = {p: g for p, g in labs.groupby("pid")}
NAMES = sorted(labs.lab_name.unique()); assert len(NAMES) == 20


def features(pid, iq):
    """the recent_4q block of build_lab_features.py for one scan (window [iq-4, iq-1])."""
    out = {c: np.nan for c in LAB}
    g = idx.get(pid)
    if g is None or len(g) == 0:
        return out
    w = g[(g.disease_quarter >= iq - 4) & (g.disease_quarter <= iq - 1)]
    for nm in NAMES:
        sub = w[w.lab_name == nm]
        if len(sub) == 0:
            out[f"lab_{nm}_recent_4q_n_high"] = 0.0; out[f"lab_{nm}_recent_4q_n_tests"] = 0.0
        else:
            out[f"lab_{nm}_recent_4q_median"] = float(sub["AVG"].median())
            out[f"lab_{nm}_recent_4q_max"] = float(sub["AVG"].max())
            out[f"lab_{nm}_recent_4q_n_high"] = float(sub["num_of_high_pathological"].fillna(0).sum())
            out[f"lab_{nm}_recent_4q_n_tests"] = float(sub["num_of_tests"].fillna(0).sum())
    return out


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all(np.isclose(a, b, equal_nan=True)))


stored = full[LAB].apply(pd.to_numeric, errors="coerce")
pidc = full.patient_id.map(B.canon_pid)
new_rows, n_repro, n_changed, n_reach = {}, 0, 0, 0
for r in np.where(pre)[0]:
    f_old_rule = features(pidc[r], int(np.round(x[r])))
    f_new = features(pidc[r], int(np.floor(x[r])))
    st = stored.iloc[r].to_numpy()
    n_repro += same([f_old_rule[c] for c in LAB], st)            # gate: this code reproduces the stored block
    n_reach += int(np.round(x[r]) > np.floor(x[r]))
    if not same([f_new[c] for c in LAB], st):
        n_changed += 1
    new_rows[full.acc[r]] = f_new
fmt = lambda v: "" if (v is None or (isinstance(v, float) and np.isnan(v))) else repr(float(v))
summary = {"definition": __doc__.split("\n\n")[1], "rows": int(len(full)), "max_abs_diff_table_vs_v007_years": MAXDIFF, "scans_before_diagnosis": int(pre.sum()),
           "by_modality": {m: int((pre & full.modality.eq(m).to_numpy()).sum()) for m in ("mr", "ct")},
           "window_reached_scan_quarter": n_reach, "stored_block_reproduced_with_the_stored_rule": n_repro,
           "rows_whose_lab_block_changed": n_changed, "cohorts": {}}
print(json.dumps(summary, indent=1))
assert n_repro >= 0.9 * pre.sum(), "the stored features are not reproduced for the pre-diagnosis rows; stop"
for old, new in COHORTS.items():
    t = pd.read_csv(src(old), dtype=str, keep_default_na=False)
    a = norm(t.accession_number)
    hit = a.isin(new_rows).to_numpy()
    for i in np.where(hit)[0]:
        f = new_rows[a.iloc[i]]
        for c in LAB:
            t.iat[i, t.columns.get_loc(c)] = fmt(f[c])
    os.makedirs(f"{V3}/{new}", exist_ok=False)
    t.to_csv(f"{V3}/{new}/{NAME}", index=False)
    chk = pd.read_csv(f"{V3}/{new}/{NAME}", dtype=str, keep_default_na=False)
    orig = pd.read_csv(src(old), dtype=str, keep_default_na=False)
    other = [c for c in orig.columns if c not in LAB]
    assert chk[other].equals(orig[other]) and chk.loc[~hit, LAB].equals(orig.loc[~hit, LAB]), "untouched cells changed"
    summary["cohorts"][new] = {"rows": int(len(t)), "rows_rewritten": int(hit.sum())}
    print("WROTE", f"{V3}/{new}/{NAME}", summary["cohorts"][new], flush=True)
json.dump(summary, open(f"{V3}/labfix/labfix_summary.json", "x"), indent=1)
