"""A3: scanner / reconstruction tags of the series actually used (split-table main_series_uid; MRE also t1_series_uid),
from epiirn_150626.db `dicoms` (one row per series), by centre and modality. Whole split table (7,170) and the
prognostic cohort (in_prognosis_cohort). READ-ONLY."""
import json

import pandas as pd

from common import SPLIT, pid, ro, write_json

WANT = ["ManufacturerModelName", "Manufacturer", "MagneticFieldStrength", "ConvolutionKernel", "SliceThickness",
        "ContrastBolusAgent", "ContrastBolusStartTime"]
con = ro()
cols = [r[1] for r in con.execute("PRAGMA table_info(dicoms)")]
have = [c for c in WANT if c in cols]
missing = [c for c in WANT if c not in cols]
db = pd.read_sql_query(f"SELECT SeriesInstanceUID, Modality, {', '.join(have)} FROM dicoms", con)
con.close()
db["SeriesInstanceUID"] = db.SeriesInstanceUID.astype(str).str.strip()
n_dup_uid = int(db.SeriesInstanceUID.duplicated().sum())
# a series can appear in more than one delivery row; check the wanted tags agree, keep the first
conflict = {c: int((db.groupby("SeriesInstanceUID")[c].nunique(dropna=True) > 1).sum()) for c in have}
db = db.drop_duplicates("SeriesInstanceUID")

t = pd.read_csv(SPLIT, low_memory=False)
t["modality"] = t.modality.astype(str).str.upper()
t["patient_id"] = pid(t.patient_id)
PER_MOD = {"MR": ["ManufacturerModelName", "Manufacturer", "MagneticFieldStrength", "SliceThickness"],
           "CT": ["ManufacturerModelName", "Manufacturer", "ConvolutionKernel", "SliceThickness",
                  "ContrastBolusAgent", "ContrastBolusStartTime"]}


def norm(s):
    s = s.astype(str).str.strip()
    return s.where(~s.isin(["", "None", "nan", "NaN"]))


def summ(x, tags):
    out = {"n": int(len(x)), "matched_in_db": int(x._m.sum())}
    for c in tags:
        if c not in have:
            continue
        v = norm(x[c])
        out[c] = {"non_null_pct": round(100 * float(v.notna().mean()), 1) if len(x) else None,
                  "top": {str(k): int(n) for k, n in v.value_counts().head(12).items()}}
    return out


res = {"db": "epiirn_150626.db", "looked_for": WANT, "columns_present": have, "columns_not_in_dicoms": missing,
       "dicoms_duplicate_uid_rows": n_dup_uid, "uids_with_conflicting_tag_values": conflict}
for series_col, mods in (("main_series_uid", ("MR", "CT")), ("t1_series_uid", ("MR",))):
    x = t[t.modality.isin(mods)].copy()
    x["uid"] = x[series_col].astype(str).str.strip()
    x = x[~x.uid.isin(["", "nan", "None"])]
    x = x.merge(db, left_on="uid", right_on="SeriesInstanceUID", how="left", indicator=True)
    x["_m"] = x._merge == "both"
    blk = {}
    for pop, xx in (("all_split", x), ("prognostic_cohort", x[x.in_prognosis_cohort.astype(str) == "True"])):
        blk[pop] = {}
        for m in mods:
            xm = xx[xx.modality == m]
            blk[pop][m] = {"all_centres": summ(xm, PER_MOD[m])}
            for cc, g in xm.groupby("centre_code"):
                blk[pop][m][f"centre_{cc}"] = summ(g, PER_MOD[m])
    res[series_col] = blk
res["centre_code_names"] = {str(k): sorted(map(str, v)) for k, v in t.groupby("centre_code").centre.unique().items()}
res["n_t1_series_uid_present_MR"] = int((t[t.modality == "MR"].t1_series_uid.astype(str).str.strip()
                                         .replace({"nan": "", "None": ""}) != "").sum())
print(json.dumps(res, indent=1)[:6000])
write_json("a3_scanner_db.json", res)
