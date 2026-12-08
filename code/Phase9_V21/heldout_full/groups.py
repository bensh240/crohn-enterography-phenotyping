"""groups.py - per-exam centre / vendor / field strength for the 7,170 Stage-1 studies, and the held-out group
definitions of the external-style validations (paper/revision_r1/06_validation_design.md). Read-only.

Centre = site_lookup/accession_site_lookup_150626.csv `site`. Vendor / field = dicoms.Manufacturer /
MagneticFieldStrength over the exam's series of its modality; more than one value -> "mixed"; none -> "unknown".
"""
import sqlite3

import numpy as np
import pandas as pd

SYN = "/path/to/data/Phase9_V21"
CV5 = f"{SYN}/data_clean_cd_cv5"
DB = "/path/to/registry_db/epiirn_150626.db"
SITE = "/path/to/code/site_lookup/accession_site_lookup_150626.csv"


def norm(a):
    return a.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def stage1_table():
    """the 7,170 Stage-1 studies (all prediction columns of the fold CSVs) + centre / vendor / field."""
    s1 = pd.concat([pd.read_csv(f"{CV5}/fold_0/{s}.csv", low_memory=False) for s in ("train", "val", "test")],
                   ignore_index=True)
    s1["acc"] = norm(s1.accession_number)
    s1["pid"] = norm(s1.patient_id)
    s1["fold"] = s1["fold"].astype(float).astype(int)
    s1["mod"] = s1.modality.str.lower()
    site = pd.read_csv(SITE, dtype=str)
    site = dict(zip(norm(site.accession_number), site.site))
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    d = pd.read_sql("SELECT AccessionNumber, Modality, Manufacturer, MagneticFieldStrength FROM dicoms", con)
    con.close()
    d["acc"] = norm(d.AccessionNumber)
    d = d[d.acc.isin(set(s1.acc))]
    d["Modality"] = d.Modality.str.upper()
    d["vendor"] = d.Manufacturer.fillna("").str.upper().str.extract(r"(GE|PHILIPS|SIEMENS|TOSHIBA|CANON)", expand=False)
    d["field"] = pd.to_numeric(d.MagneticFieldStrength, errors="coerce").round(1).astype(str)

    def per_exam(mod, col):
        sub = d[(d.Modality == mod) & d[col].notna() & (d[col] != "nan")]
        return sub.groupby("acc")[col].agg(lambda x: x.iloc[0] if x.nunique() == 1 else "mixed")

    mrv, mrf, ctv = per_exam("MR", "vendor"), per_exam("MR", "field"), per_exam("CT", "vendor")
    mr = s1["mod"] == "mr"
    s1["centre"] = s1.acc.map(site).fillna("unknown")
    s1["vendor"] = np.where(mr, s1.acc.map(mrv), s1.acc.map(ctv))
    s1["vendor"] = s1["vendor"].fillna("unknown")
    s1["field"] = np.where(mr, s1.acc.map(mrf), "na")
    s1["field"] = s1["field"].fillna("unknown")
    return s1


# held-out group G of each experiment: exams tested; `exclude_unknown` = exams whose group membership cannot be
# ruled out, removed from training (not tested). All exams of a patient with any exam in G (or excluded) leave training.
EXPERIMENTS = {
    "loco_A": dict(test=lambda s: s.centre == "Centre A", unsure=lambda s: s.centre == "unknown"),
    "loco_B": dict(test=lambda s: s.centre == "Centre B", unsure=lambda s: s.centre == "unknown"),
    "loco_C": dict(test=lambda s: s.centre == "Centre C", unsure=lambda s: s.centre == "unknown"),
    "out_3T": dict(test=lambda s: (s["mod"] == "mr") & s.field.isin(["3.0", "mixed"]),
                   unsure=lambda s: (s["mod"] == "mr") & (s.field == "unknown")),
    "ct_GE": dict(test=lambda s: (s["mod"] == "ct") & (s.vendor == "GE"),
                  unsure=lambda s: (s["mod"] == "ct") & s.vendor.isin(["unknown", "mixed"])),
    "ct_PHILIPS": dict(test=lambda s: (s["mod"] == "ct") & (s.vendor == "PHILIPS"),
                       unsure=lambda s: (s["mod"] == "ct") & s.vendor.isin(["unknown", "mixed"])),
}


def split_experiment(s1, exp):
    """-> (test_mask, train_pool_mask, n_excluded_exams) over s1 rows."""
    e = EXPERIMENTS[exp]
    test = e["test"](s1).to_numpy()
    unsure = e["unsure"](s1).to_numpy() & ~test
    bad_pat = set(s1.loc[test | unsure, "pid"])
    pool = ~s1.pid.isin(bad_pat).to_numpy()
    return test, pool, int((~test & ~pool).sum())
