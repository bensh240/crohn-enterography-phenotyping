"""A3b: CT reconstruction tags absent from the `dicoms` table (ConvolutionKernel) read from the DICOM header of the
CT series actually used (split table main_series_path; first file, pydicom stop_before_pixels), by centre.
Path resolution identical to revision_extra/ct_contrast.py (config.json folders[source], source from
epiirn_v0.0.6.db for that relpath). READ-ONLY on the DICOM store."""
import json
import os
import sys

import pandas as pd
import pydicom

sys.path.insert(0, "/path/to/code/Phase9_V21/scripts")
import preprocess_ct as base  # noqa: E402
from common import OUT, SPLIT, ro, write_json  # noqa: E402

if os.path.exists(f"{OUT}/a3b_ct_headers.json"):
    sys.exit("REFUSE: a3b_ct_headers.json exists")
TAGS = ["ConvolutionKernel", "SliceThickness", "SpacingBetweenSlices", "Manufacturer", "ManufacturerModelName",
        "ContrastBolusAgent", "ContrastBolusStartTime", "SeriesInstanceUID"]
t = pd.read_csv(SPLIT, low_memory=False)
ct = t[t.modality.astype(str).str.upper() == "CT"].copy()
LIMIT = int(os.environ.get("A3B_LIMIT", "0"))
if LIMIT:
    ct = ct.head(LIMIT)
folders = json.load(open(base.CONFIG_PATH))["folders"]
con = ro("/path/to/registry_db/OldDatabases/epiirn_v0.0.6.db")
src_of = dict(con.execute("SELECT relpath, source FROM dicoms WHERE Modality='CT' AND relpath IS NOT NULL").fetchall())
con.close()
recs = []
for _, r in ct.iterrows():
    rec = {"centre_code": r.centre_code, "in_prognosis_cohort": str(r.in_prognosis_cohort) == "True",
           "uid_split": str(r.main_series_uid).strip()}
    try:
        rel = str(r.main_series_path)
        d = os.path.join(str(folders[str(src_of[rel]).lower().strip()]), rel)
        f = sorted(x for x in os.listdir(d) if not x.startswith("."))[0]
        ds = pydicom.dcmread(os.path.join(d, f), stop_before_pixels=True, force=True)
        for k in TAGS:
            v = ds.get(k, None)
            if isinstance(v, pydicom.multival.MultiValue):
                v = "\\".join(map(str, v))
            rec[k] = None if v in (None, "") else str(v).strip()
        rec["status"] = "ok"
    except Exception as e:
        rec["status"] = f"fail: {type(e).__name__}"
    recs.append(rec)
df = pd.DataFrame(recs)
ok = df[df.status == "ok"]


def summ(x):
    out = {"n": int(len(x)),
           "uid_matches_split_table": int((x.SeriesInstanceUID == x.uid_split).sum())}
    for c in TAGS[:-1]:
        v = x[c].where(x[c].notna() & (x[c].astype(str).str.strip() != ""))
        out[c] = {"non_null_pct": round(100 * float(v.notna().mean()), 1) if len(x) else None,
                  "top": {str(k): int(n) for k, n in v.value_counts().head(12).items()}}
    return out


res = {"population": "CT studies of the imaging split table", "n": int(len(df)), "n_read": int(len(ok)),
       "failures": {str(k): int(v) for k, v in df.loc[df.status != "ok", "status"].value_counts().items()},
       "all_split": {"all_centres": summ(ok), **{f"centre_{c}": summ(g) for c, g in ok.groupby("centre_code")}},
       "prognostic_cohort": {"all_centres": summ(ok[ok.in_prognosis_cohort]),
                             **{f"centre_{c}": summ(g) for c, g in ok[ok.in_prognosis_cohort].groupby("centre_code")}}}
print(json.dumps(res, indent=1)[:8000])
if LIMIT:
    print("TEST RUN, not written")
else:
    write_json("a3b_ct_headers.json", res)
