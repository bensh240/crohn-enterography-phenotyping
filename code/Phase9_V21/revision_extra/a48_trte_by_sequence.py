"""a48_trte_by_sequence.py - TR/TE of the Stage-1 input series by centre and sequence type (npj DM R1, R2.3 / R1.6).

A32 summarized TR/TE per centre over all T2 inputs, but at centres B and C the T2 input mixes balanced SSFP (TrueFISP,
TE about 1.4 ms) with turbo/single-shot spin echo (TE about 80-100 ms), so one median per centre is not meaningful.
Here the T2 inputs are split by the DICOM ScanningSequence tag:
  gradient echo  : ScanningSequence contains GR and not SE (TrueFISP / balanced SSFP; checked against the description)
  spin echo      : SE without IR (TSE, HASTE, single-shot TSE)
  inversion rec. : SE with IR (STIR)
T1 inputs: the 479 series identified by UID in the split table (standard tags; Philips mDIXON TE is 0 in the standard
tag, see A41 for the private tag). Read-only: SQLite opened with mode=ro, no image data read.

Run (argus01, CPU, seconds):  python revision_extra/a48_trte_by_sequence.py [--out-dir D]
Writes revx_A48.json (refuses to overwrite unless NFULL_OVERWRITE=1).
"""
import argparse
import json
import os
import sqlite3
from collections import Counter

import numpy as np
import pandas as pd

SYN = "/path/to/data/Phase9_V21"
SPLIT_TABLE = f"{SYN}/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv"
DB = "/path/to/registry_db/epiirn_150626.db"
COLS = ["SeriesInstanceUID", "Modality", "ScanningSequence", "SequenceVariant", "SequenceName", "SeriesDescription",
        "RepetitionTime", "EchoTime", "FlipAngle"]

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=f"{SYN}/clean_cd/v3_outcomes")
ap.add_argument("--a32", default=f"{SYN}/clean_cd/v3_outcomes/revx_A32.json")
a = ap.parse_args()
out = f"{a.out_dir}/revx_A48.json"
if os.path.exists(out) and os.environ.get("NFULL_OVERWRITE") != "1":
    raise SystemExit(f"REFUSE: {out} exists")


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def q(v):
    v = np.asarray(pd.to_numeric(pd.Series(v), errors="coerce").dropna(), float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "q1": float(np.percentile(v, 25)),
            "q3": float(np.percentile(v, 75)), "min": float(v.min()), "max": float(v.max())}


def seq_class(ss):
    s = str(ss).upper()
    if "GR" in s and "SE" not in s:
        return "gradient_echo"
    if "SE" in s and "IR" in s:
        return "inversion_recovery"
    if "SE" in s:
        return "spin_echo"
    return "other_or_missing"


st = pd.read_csv(SPLIT_TABLE, low_memory=False)
st["accession_number"] = norm(st.accession_number)
st["modality"] = st.modality.str.strip().str.lower()
assert st.accession_number.is_unique and len(st) == 7170 and set(st.modality) == {"mr", "ct"}
mr = st[st.modality == "mr"]
uids = sorted(set(mr.main_series_uid.dropna()) | set(mr.t1_series_uid.dropna()))

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
rows = []
for i in range(0, len(uids), 900):
    chunk = uids[i:i + 900]
    rows.append(pd.read_sql(f"SELECT {','.join(COLS)} FROM dicoms WHERE SeriesInstanceUID IN ({','.join('?' * len(chunk))})",
                            con, params=chunk))
con.close()
ser = pd.concat(rows).groupby("SeriesInstanceUID").first()

res = {"definition": __doc__.split("Run (")[0].strip(), "split_table": SPLIT_TABLE, "db": DB}
for kind, col in (("mr_t2", "main_series_uid"), ("mr_t1", "t1_series_uid")):
    sub = mr[mr[col].notna()]
    s = ser.reindex(sub[col].values)
    s["centre"] = sub.centre_code.values
    s["cls"] = [seq_class(x) for x in s.ScanningSequence]
    r = {"n_series": int(len(sub)), "found": int(s.Modality.notna().sum()), "by_centre": {}}
    for c, g in s.groupby("centre"):
        rc = {"n": int(len(g)), "classes": {}}
        for k, h in g.groupby("cls"):
            desc = Counter(h.SeriesDescription.fillna("missing").astype(str).str.lower()).most_common(5)
            rc["classes"][k] = {"n": int(len(h)), "TR": q(h.RepetitionTime), "TE": q(h.EchoTime),
                                "FlipAngle": q(h.FlipAngle),
                                "SequenceName": dict(Counter(h.SequenceName.fillna("missing").astype(str)).most_common(4)),
                                "SeriesDescription_top": desc}
        r["by_centre"][c] = rc
    res[kind] = r
    assert r["found"] == r["n_series"], (kind, r["found"], r["n_series"])

# consistency with A32: per-centre series counts must match
a32 = json.load(open(a.a32))
for kind in ("mr_t2", "mr_t1"):
    for c, v in res[kind]["by_centre"].items():
        assert v["n"] == a32[kind]["by_centre"][c]["n"], (kind, c, v["n"], a32[kind]["by_centre"][c]["n"])
json.dump(res, open(out, "w"), indent=1, default=float)
print("WROTE", out)
for kind in ("mr_t2", "mr_t1"):
    for c, v in res[kind]["by_centre"].items():
        for k, h in v["classes"].items():
            print(kind, c, k, h["n"], "TR", h["TR"].get("median"), "TE", h["TE"].get("median"),
                  "TEq", h["TE"].get("q1"), h["TE"].get("q3"), h["SeriesDescription_top"][:2])
