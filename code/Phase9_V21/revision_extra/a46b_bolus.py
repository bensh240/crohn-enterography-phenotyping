#!/usr/bin/env python3
"""A46b: delay of each DIXON phase after the start of the contrast injection (ContrastBolusStartTime), for the
multi-phase source series in which the header records it. Read-only. Input: A46 per-exam CSV (server).
Writes clean_cd/v3_outcomes/revx_A46b.json (summary only). RX_TEST_DIR=<dir> -> test output; --limit N for tests."""
import argparse
import csv
import datetime as dt
import json
import os
import sqlite3
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pydicom

A46CSV = "/path/to/data/Phase9_V21/revision_extra/t1_phase/a46_per_exam.csv"
DB = "/path/to/registry_db/epiirn_150626.db"
CFG = json.load(open("/path/to/registry_db/config.json"))["folders"]
TEST = os.environ.get("RX_TEST_DIR")
OUT = f"{TEST}/revx_A46b.json" if TEST else "/path/to/data/Phase9_V21/clean_cd/v3_outcomes/revx_A46b.json"
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--procs", type=int, default=8)
args = ap.parse_args()
if os.path.exists(OUT):
    sys.exit(f"REFUSE: {OUT} exists")


def hms(t):
    t = str(t).strip()
    if not t:
        return None
    base, frac = (t.split(".") + [""])[:2]
    base = (base + "000000")[:6]
    return dt.timedelta(hours=int(base[:2]), minutes=int(base[2:4]), seconds=int(base[4:6]),
                        microseconds=int((frac + "000000")[:6]) if frac else 0)


def job(item):
    uid, n = item
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    q = db.execute("SELECT relpath, source FROM dicoms WHERE SeriesInstanceUID=? LIMIT 1", (uid,)).fetchone()
    d = os.path.join(CFG[str(q[1]).lower()], q[0])
    files = sorted(f for f in os.listdir(d) if not f.startswith("."))
    idx = np.unique(np.linspace(0, len(files) - 1, min(60, len(files))).astype(int))
    acq, bolus = set(), set()
    for i in idx:
        ds = pydicom.dcmread(os.path.join(d, files[i]), stop_before_pixels=True, force=True)
        if ds.get("AcquisitionTime"):
            acq.add(hms(ds.AcquisitionTime))
        if ds.get("ContrastBolusStartTime"):
            bolus.add(hms(ds.ContrastBolusStartTime))
    acq = sorted(a for a in acq if a is not None)
    if len(acq) != n or len(bolus) != 1:
        return {"uid": uid, "status": f"groups {len(acq)} vs {n}, bolus values {len(bolus)}"}
    b = bolus.pop()
    return {"uid": uid, "status": "ok", "n": n, "delay_s": [round((a - b).total_seconds(), 1) for a in acq]}


rows = list(csv.DictReader(open(A46CSV)))
series = sorted({(r["uid"], int(r["n_phase_files"])) for r in rows if r["bolus_start"] and r["n_phase_files"].isdigit()
                 and int(r["n_phase_files"]) >= 2})
used = defaultdict(list)
for r in rows:
    if r["bolus_start"] and r["phase_used"]:
        used[r["uid"]].append(r["phase_used"])
if args.limit:
    series = series[:args.limit]
with Pool(args.procs) as p:
    res = p.map(job, series, chunksize=4)
ok = [x for x in res if x["status"] == "ok"]
q = lambda v: {"n": len(v), "median": float(np.median(v)), "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75)),
               "min": float(np.min(v)), "max": float(np.max(v))} if v else {"n": 0}
summ = {"n_series_with_bolus_start": len(series), "n_ok": len(ok),
        "status_other": sorted({x["status"] for x in res if x["status"] != "ok"})[:10]}
for n in sorted({x["n"] for x in ok}):
    sub = [x for x in ok if x["n"] == n]
    summ[f"{n}phases"] = {f"phase{i + 1}_delay_after_bolus_s": q([x["delay_s"][i] for x in sub]) for i in range(n)}
    summ[f"{n}phases"]["used_phase_delay_s"] = q([x["delay_s"][int(f.split(".")[0]) - 1] for x in sub
                                                  for f in used[x["uid"]] if f != "0.nii.gz"])
json.dump(summ, open(OUT, "w"), indent=1)
print(json.dumps(summ, indent=1))
