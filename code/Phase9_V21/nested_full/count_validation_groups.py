"""count_validation_groups.py - exam / patient / event counts per held-out group for the external-style validations
(full-system LOCO, leave-3T-out, CT leave-one-vendor-out). Read-only (DB opened with mode=ro). Aggregates only.

Centre = site_lookup/accession_site_lookup_150626.csv `site` (verified 4,446/4,446 vs outcomes.source, 13 Oct 2026).
Vendor / field = dicoms.Manufacturer / MagneticFieldStrength over the exam's series of the same modality; an exam
with more than one value is reported as "mixed" (counted, not guessed).
Populations: Stage 1 = 7,170 studies (data_clean_cd_cv5 fold_0 train+val+test); Stage 2 = v3 survival table (5,148).

  python nested_full/count_validation_groups.py   (Argus01, crohn_vlm, CPU, ~1 min)
"""
import json
import os
import sqlite3

import numpy as np
import pandas as pd

SYN = "/path/to/data/Phase9_V21"
DB = "/path/to/registry_db/epiirn_150626.db"
SITE = "/path/to/code/site_lookup/accession_site_lookup_150626.csv"
HERE = os.path.dirname(os.path.abspath(__file__))


def norm(a):
    return a.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


s1 = pd.concat([pd.read_csv(f"{SYN}/data_clean_cd_cv5/fold_0/{s}.csv", low_memory=False) for s in ("train", "val", "test")])
s1["acc"] = norm(s1.accession_number)
s2 = pd.read_csv(f"{SYN}/clean_cd/v3_outcomes/phase2_survival_cd_from_master_v3.csv", low_memory=False)
s2["acc"] = norm(s2.accession_number)

site = pd.read_csv(SITE, dtype=str)
site["acc"] = norm(site.accession_number)
site = dict(zip(site.acc, site.site))

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
d = pd.read_sql("SELECT AccessionNumber, Modality, Manufacturer, ManufacturerModelName, MagneticFieldStrength FROM dicoms", con)
con.close()
d["acc"] = norm(d.AccessionNumber)
d = d[d.acc.isin(set(s1.acc))]
d["Modality"] = d.Modality.str.upper()
d["vendor"] = d.Manufacturer.fillna("").str.upper().str.extract(r"(GE|PHILIPS|SIEMENS|TOSHIBA|CANON)", expand=False).fillna("OTHER")
d["field"] = pd.to_numeric(d.MagneticFieldStrength, errors="coerce").round(1)


def per_exam(mod_db, col):
    sub = d[d.Modality == mod_db].dropna(subset=[col])
    sub = sub[sub[col] != "OTHER"] if col == "vendor" else sub
    g = sub.groupby("acc")[col].agg(lambda x: x.iloc[0] if x.nunique() == 1 else "mixed")
    return g


mr_vendor, mr_field, ct_vendor = per_exam("MR", "vendor"), per_exam("MR", "field"), per_exam("CT", "vendor")


def annotate(df):
    df = df.copy()
    df["centre"] = df.acc.map(site).fillna("unknown")
    mr = df.modality.str.lower() == "mr"
    df["vendor"] = np.where(mr, df.acc.map(mr_vendor), df.acc.map(ct_vendor))
    df["vendor"] = df["vendor"].fillna("unknown")
    df["field"] = np.where(mr, df.acc.map(mr_field).astype(str), "")
    df.loc[mr & df.field.isin(["nan", "None"]), "field"] = "unknown"
    return df


s1, s2 = annotate(s1), annotate(s2)
out = {"stage1_n": int(len(s1)), "stage2_n": int(len(s2))}


def tab(df, by, events):
    g = df.groupby(by)
    t = pd.DataFrame({"exams": g.size(), "patients": g.patient_id.nunique()})
    if events:
        for o in ("surgery", "steroid", "biologic"):
            t[f"ev_{o}"] = g[f"event_{o}"].apply(lambda x: int(pd.to_numeric(x, errors="coerce").fillna(0).sum()))
    return t


for name, df, ev in (("stage1", s1, False), ("stage2", s2, True)):
    for by in (["centre", "modality"], ["centre", "modality", "vendor"], ["centre", "modality", "field"]):
        t = tab(df, by, ev)
        key = f"{name}_by_{'_'.join(by)}"
        out[key] = {" / ".join(map(str, k)): v for k, v in t.to_dict("index").items()}
        print(f"\n== {name}: {' x '.join(by)}\n{t.to_string()}")
json.dump(out, open(f"{HERE}/validation_group_counts.json", "w"), indent=2, default=int)
print("\nWROTE", f"{HERE}/validation_group_counts.json")
