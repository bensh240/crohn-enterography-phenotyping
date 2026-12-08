#!/usr/bin/env python3
"""A41: real T1 echo times from Philips private tag (2001,1025) 'Echo Time Display MR'.

Population: MR exams in the imaging split table with a recorded t1_series_uid (same 479 as A32).
Philips mDIXON water images carry EchoTime=0 in (0018,0081); the acquisition echoes are stored
as a string such as '1.78/3.2' in (2001,1025). One file per series is read, read-only.
"""
import csv, json, os, sqlite3, sys
from collections import Counter, defaultdict
import pydicom

SPLIT = "/path/to/data/Phase9_V21/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv"
DB = "/path/to/registry_db/epiirn_150626.db"
CFG = json.load(open("/path/to/registry_db/config.json"))["folders"]
OUT = "/path/to/data/Phase9_V21/clean_cd/v3_outcomes/revx_A41.json"


def parse_display(v):
    if v is None:
        return None
    s = v.decode(errors="ignore") if isinstance(v, bytes) else str(v)
    out = []
    for part in s.replace("\\", "/").split("/"):
        try:
            out.append(round(float(part.strip()), 2))
        except ValueError:
            pass
    return out or None


def main():
    rows = [r for r in csv.DictReader(open(SPLIT)) if r["modality"] == "MR" and r["t1_series_uid"]]
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    recs, err = [], Counter()
    for r in rows:
        q = db.execute("SELECT relpath, source, EchoTime, RepetitionTime, SeriesDescription FROM dicoms "
                       "WHERE SeriesInstanceUID=? LIMIT 1", (r["t1_series_uid"],)).fetchone()
        if not q:
            err["uid_not_in_db"] += 1
            continue
        relpath, source, db_te, db_tr, desc = q
        base = CFG.get(str(source).lower())
        d = os.path.join(base, relpath) if base else None
        if not d or not os.path.isdir(d):
            err["dir_missing"] += 1
            continue
        files = sorted(f for f in os.listdir(d) if not f.startswith("."))
        if not files:
            err["no_files"] += 1
            continue
        try:
            ds = pydicom.dcmread(os.path.join(d, files[0]), stop_before_pixels=True, force=True)
        except Exception:
            err["read_fail"] += 1
            continue
        priv = None
        try:
            priv = parse_display(ds[0x2001, 0x1025].value)
        except KeyError:
            pass
        std = ds.get("EchoTime")
        recs.append({"accession": r["accession_number"], "centre": r["centre_code"], "desc": desc,
                     "vendor": str(ds.get("Manufacturer", "")),
                     "image_type": list(ds.get("ImageType", [])),
                     "std_te": float(std) if std not in (None, "") else None,
                     "db_te": db_te, "db_tr": db_tr, "private_te": priv})

    summ = {}
    for c in sorted({x["centre"] for x in recs}):
        sub = [x for x in recs if x["centre"] == c]
        std0 = [x for x in sub if not x["std_te"]]
        summ[c] = {
            "n": len(sub),
            "std_te_zero": len(std0),
            "std_te_zero_with_private": sum(1 for x in std0 if x["private_te"]),
            "std_te_zero_no_te_anywhere": sum(1 for x in std0 if not x["private_te"]),
            "private_te_patterns": Counter("/".join(map(str, x["private_te"])) for x in sub if x["private_te"]).most_common(10),
            "std_te_nonzero_values": Counter(round(x["std_te"], 2) for x in sub if x["std_te"]).most_common(10),
            "vendors": Counter(x["vendor"] for x in sub).most_common(),
        }
    out = {"population": "MR exams in split table with t1_series_uid", "n_rows": len(rows),
           "n_read": len(recs), "errors": dict(err), "by_centre": summ, "series": recs}
    json.dump(out, open(OUT, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "series"}, indent=1, default=str))


if __name__ == "__main__":
    main()
