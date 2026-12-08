#!/usr/bin/env python3
"""A46: which post-contrast T1 phase entered the model, and when it was acquired (R1.2, R2.3). Read-only.

Population: the 5,713 MRE examinations of the imaging split table (t1_source_path of 23 Oct 2026).
1. Provenance per examination: source kind (Singles / Singles2Final t1_img.nii.gz, T1/<acc>/<series>/<k>.nii.gz
   fallback, DICOM folder fallback, none), source series UID, number of phase files of that series in T1/, and the
   phase file used. Singles: series from Singles/<acc>/metadata.csv (row with the T1 description) and the phase
   by matching the size of t1_img.nii.gz to the phase files (exact byte size, md5 if several match).
   Phase files: DIXON series are split by acquisition time into 1.nii.gz, 2.nii.gz, ... (t1_dixon.py, 1-based);
   single series are 0.nii.gz (t1.py).
2. Timing for multi-phase source series: DICOM headers of the original series (epiirn_150626 dicoms relpath + config
   folders), grouped by AcquisitionDate+AcquisitionTime as t1_dixon.py does; seconds of each phase after phase 1;
   ContrastBolusAgent / Route / StartTime when present. Up to 60 files spread over the folder are read; if the number
   of time groups differs from the number of phase files, all files are read (cap 3,000).
3. 5-phase series: examinations whose T1/ folder has a 5-phase series, and where their T1 came from.

  python a46_t1_phase.py [--max-timing N] [--procs 8]        (argus01, crohn_vlm, CPU)
Writes SYN/revision_extra/t1_phase/a46_per_exam.csv (accessions; stays on the server) and
clean_cd/v3_outcomes/revx_A46.json (summary, no identifiers). Refuses to overwrite. RX_TEST_DIR=<dir> -> test output.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pydicom

SPLIT = "/path/to/data/Phase9_V21/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv"
DB = "/path/to/registry_db/epiirn_150626.db"
CFG = json.load(open("/path/to/registry_db/config.json"))["folders"]
T1DIR = "/path/to/mre_nifti/T1"
TEST = os.environ.get("RX_TEST_DIR")
OUT_CSV = f"{TEST}/a46_per_exam.csv" if TEST else "/path/to/data/Phase9_V21/revision_extra/t1_phase/a46_per_exam.csv"
OUT_JSON = f"{TEST}/revx_A46.json" if TEST else "/path/to/data/Phase9_V21/clean_cd/v3_outcomes/revx_A46.json"

ap = argparse.ArgumentParser()
ap.add_argument("--max-timing", type=int, default=0, help="0 = all multi-phase source series")
ap.add_argument("--limit", type=int, default=0, help="test: first N examinations only")
ap.add_argument("--procs", type=int, default=8)
ap.add_argument("--centre", default="", help="test: one centre code only")
ap.add_argument("--max-intensity", type=int, default=600, help="series for the per-phase intensity check")
args = ap.parse_args()
for f in (OUT_CSV, OUT_JSON):
    if os.path.exists(f):
        sys.exit(f"REFUSE: {f} exists")
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def phase_files(acc, uid):
    d = os.path.join(T1DIR, acc, uid)
    return sorted(f for f in os.listdir(d) if f.endswith(".nii.gz")) if os.path.isdir(d) else []


def all_t1_series(acc):
    d = os.path.join(T1DIR, acc)
    return {s: phase_files(acc, s) for s in os.listdir(d) if os.path.isdir(os.path.join(d, s))} if os.path.isdir(d) else {}


def singles_series(src_dir):
    """T1 series UID from Singles*/<acc>/metadata.csv: the row that is not the T2 (t2_img) series."""
    mp = os.path.join(src_dir, "metadata.csv")
    if not os.path.exists(mp):
        return None, None
    rows = list(csv.DictReader(open(mp)))
    t1 = [r for r in rows if "t2" not in r["series_description"].lower()]
    return (t1[0]["series_id"], t1[0]["series_description"]) if len(t1) == 1 else (None, None)


def provenance(r):
    acc, p = r["accession_number"], r["t1_source_path"]
    rec = {"accession": acc, "centre": r["centre_code"], "split": r["split"], "cd": r["IBD_subtype"],
           "kind": "none", "uid": "", "n_phase_files": "", "phase_used": "", "match": ""}
    if not p:
        return rec
    if "/Singles" in p:
        rec["kind"] = "singles2final" if "/Singles2Final/" in p else "singles"
        uid, _ = singles_series(os.path.dirname(p))
        series = all_t1_series(acc)
        size = os.path.getsize(p)
        cands = [(s, f) for s, fs in series.items() for f in fs if os.path.getsize(os.path.join(T1DIR, acc, s, f)) == size]
        if len(cands) > 1:
            h = md5(p)
            cands = [(s, f) for s, f in cands if md5(os.path.join(T1DIR, acc, s, f)) == h]
        if len(cands) == 1:
            rec["uid"], rec["phase_used"] = cands[0]
            rec["n_phase_files"] = len(series[cands[0][0]])
            rec["match"] = "size" + ("" if uid in (None, cands[0][0]) else "_uid_differs_from_metadata")
        else:
            rec["uid"] = uid or ""; rec["match"] = f"no_unique_file_match({len(cands)})"
            if uid and uid in series:
                rec["n_phase_files"] = len(series[uid])
    elif p.startswith(T1DIR):
        parts = p.split("/")
        rec["kind"] = "t1_fallback_largest"
        rec["uid"], rec["phase_used"] = parts[-2], parts[-1]
        rec["n_phase_files"] = len(phase_files(acc, parts[-2])); rec["match"] = "path"
    else:
        rec["kind"] = "dicom_folder"; rec["uid"] = os.path.basename(p.rstrip("/")); rec["match"] = "path"
    rec["has_5phase_series"] = int(any(len(fs) == 5 for fs in all_t1_series(acc).values()))
    return rec


def ts(ds):
    d, t = str(ds.get("AcquisitionDate", "") or ""), str(ds.get("AcquisitionTime", "") or "")
    if not d or not t:
        return None
    t = (t + "000000")[:6] + (t[6:] if "." in t else "")
    return dt.datetime.strptime(d + t.split(".")[0], "%Y%m%d%H%M%S") + dt.timedelta(
        microseconds=int((t.split(".")[1] + "000000")[:6]) if "." in t else 0)


def timing(job):
    uid, n_exp = job
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    q = db.execute("SELECT relpath, source, SeriesDescription FROM dicoms WHERE SeriesInstanceUID=? LIMIT 1", (uid,)).fetchone()
    out = {"uid": uid, "n_phase_files": n_exp}
    if not q:
        return {**out, "status": "uid_not_in_db"}
    d = os.path.join(CFG[str(q[1]).lower()], q[0]); out["description"] = q[2]
    if not os.path.isdir(d):
        return {**out, "status": "dir_missing"}
    files = sorted(f for f in os.listdir(d) if not f.startswith("."))
    def read(sel):
        groups, extra = defaultdict(int), {}
        for f in sel:
            try:
                ds = pydicom.dcmread(os.path.join(d, f), stop_before_pixels=True, force=True)
            except Exception:
                continue
            t = ts(ds)
            if t is not None:
                groups[t] += 1
            for k in ("ContrastBolusAgent", "ContrastBolusRoute", "ContrastBolusStartTime", "TemporalPositionIdentifier",
                      "NumberOfTemporalPositions"):
                v = ds.get(k)
                if v not in (None, "") and k not in extra:
                    extra[k] = str(v)
        return groups, extra
    idx = np.unique(np.linspace(0, len(files) - 1, min(60, len(files))).astype(int))
    groups, extra = read([files[i] for i in idx])
    mode = "sample60"
    if len(groups) != n_exp:
        groups, extra = read(files[:3000]); mode = "all"
    times = sorted(groups)
    out.update({"status": "ok", "mode": mode, "n_files": len(files), "n_time_groups": len(times),
                "phase_offsets_s": [round((t - times[0]).total_seconds(), 1) for t in times], **extra})
    return out


def intensity(job):
    """Per-phase 99th-percentile and mean intensity (voxels above the volume's 10th percentile) of the phase files.
    Contrast makes vessels and enhancing tissue bright, so p99 rises at the first post-contrast phase."""
    acc, uid = job
    import SimpleITK as sitk
    out = {"uid": uid, "phases": []}
    for f in phase_files(acc, uid):
        a = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(T1DIR, acc, uid, f))).astype(np.float32)
        body = a[a > np.percentile(a, 10)]
        out["phases"].append({"file": f, "p99": float(np.percentile(body, 99)), "mean": float(body.mean())})
    return out


def q_(x):
    x = np.asarray(x, float)
    return {"n": int(len(x)), "median": float(np.median(x)), "q1": float(np.percentile(x, 25)),
            "q3": float(np.percentile(x, 75)), "min": float(x.min()), "max": float(x.max())} if len(x) else {"n": 0}


def main():
    rows = [r for r in csv.DictReader(open(SPLIT)) if r["modality"] == "MR"]
    if args.centre:
        rows = [r for r in rows if r["centre_code"] == args.centre]
    if args.limit:
        rows = rows[:args.limit]
    with Pool(args.procs) as pool:
        recs = pool.map(provenance, rows, chunksize=16)
    # timing for multi-phase source series actually used
    multi = sorted({(r["uid"], int(r["n_phase_files"])) for r in recs if r["uid"] and str(r["n_phase_files"]).isdigit()
                    and int(r["n_phase_files"]) >= 2})
    if args.max_timing and len(multi) > args.max_timing:
        rng = np.random.default_rng(0)
        multi = [multi[i] for i in sorted(rng.choice(len(multi), args.max_timing, replace=False))]
    with Pool(args.procs) as pool:
        tim = {t["uid"]: t for t in pool.map(timing, multi, chunksize=4)}
    for r in recs:
        t = tim.get(r["uid"])
        r["phase_offsets_s"] = json.dumps(t.get("phase_offsets_s")) if t and t.get("status") == "ok" else ""
        r["n_time_groups"] = t.get("n_time_groups", "") if t else ""
        r["contrast_agent"] = t.get("ContrastBolusAgent", "") if t else ""
        r["bolus_start"] = t.get("ContrastBolusStartTime", "") if t else ""
        r["timing_status"] = t.get("status", "") if t else ""
        if t and t.get("status") == "ok" and r["phase_used"] not in ("", "0.nii.gz"):
            k = int(r["phase_used"].split(".")[0]); offs = t["phase_offsets_s"]
            r["used_phase_offset_s"] = offs[k - 1] if len(offs) == int(r["n_phase_files"]) and k <= len(offs) else ""
        else:
            r["used_phase_offset_s"] = ""
    multi_acc = sorted({(r["accession"], r["uid"]) for r in recs if r["uid"] and str(r["n_phase_files"]).isdigit()
                        and int(r["n_phase_files"]) >= 2})
    if len(multi_acc) > args.max_intensity:
        rng = np.random.default_rng(1)
        multi_acc = [multi_acc[i] for i in sorted(rng.choice(len(multi_acc), args.max_intensity, replace=False))]
    with Pool(args.procs) as pool:
        inten = pool.map(intensity, multi_acc, chunksize=4)
    ratio = defaultdict(lambda: defaultdict(list))
    for it in inten:
        ph = it["phases"]
        if len(ph) >= 2 and ph[0]["p99"] > 0:
            for i, x in enumerate(ph):
                ratio[len(ph)][x["file"]].append(x["p99"] / ph[0]["p99"])
    keys = list(dict.fromkeys([k for r in recs for k in r.keys()]))
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(recs)
    summ = {"population": "MRE examinations of the imaging split table (23 Oct 2026)", "n": len(recs)}
    for c in sorted({r["centre"] for r in recs}):
        sub = [r for r in recs if r["centre"] == c]
        summ[c] = {
            "n": len(sub),
            "kind": dict(Counter(r["kind"] for r in sub)),
            "kind_x_nphases_x_phase": dict(Counter(f"{r['kind']}|{r['n_phase_files']}|{r['phase_used']}" for r in sub).most_common()),
            "match_status": dict(Counter(r["match"] for r in sub)),
            "exams_with_5phase_series": int(sum(r.get("has_5phase_series", 0) for r in sub)),
            "five_phase_exams_by_kind": dict(Counter(f"{r['kind']}|{r['n_phase_files']}|{r['phase_used']}" for r in sub
                                                     if r.get("has_5phase_series"))),
        }
        for key in sorted({(r["n_phase_files"], r["phase_used"]) for r in sub if r["used_phase_offset_s"] != ""}):
            vals = [r["used_phase_offset_s"] for r in sub if (r["n_phase_files"], r["phase_used"]) == key and r["used_phase_offset_s"] != ""]
            summ[c][f"offset_s_after_phase1|{key[0]}phases|{key[1]}"] = q_(vals)
    ser = [t for t in tim.values() if t.get("status") == "ok"]
    summ["timing_series"] = {"n_requested": len(multi), "status": dict(Counter(t.get("status") for t in tim.values())),
                             "mode": dict(Counter(t.get("mode") for t in ser)),
                             "groups_equal_phase_files": int(sum(t["n_time_groups"] == t["n_phase_files"] for t in ser)),
                             "contrast_agent_present": int(sum("ContrastBolusAgent" in t for t in ser)),
                             "bolus_start_present": int(sum("ContrastBolusStartTime" in t for t in ser)),
                             "temporal_position_present": int(sum("TemporalPositionIdentifier" in t for t in ser)),
                             "descriptions": dict(Counter(t.get("description", "")[:40] for t in ser).most_common(12))}
    for n in (4, 5):
        offs = [t["phase_offsets_s"] for t in ser if t["n_phase_files"] == n and len(t["phase_offsets_s"]) == n]
        summ["timing_series"][f"{n}phase_offsets_s_by_phase"] = {f"phase{i + 1}": q_([o[i] for o in offs]) for i in range(n)}
    summ["intensity_p99_ratio_to_phase1"] = {f"{n}phases": {f: q_(v) for f, v in sorted(d_.items())}
                                             for n, d_ in sorted(ratio.items())}
    summ["intensity_n_series"] = len(inten)
    json.dump(summ, open(OUT_JSON, "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
