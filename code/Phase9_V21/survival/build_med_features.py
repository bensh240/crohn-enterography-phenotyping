#!/usr/bin/env python
"""Build per-scan medication features from epiirn_150626.medications.

CORRECTED LINKAGE (2026-06-21): the previous version mapped scan/med accessions
to patients via dicoms.PatientID, which is NULL for every Centre B scan (DICOM
anonymization). That collapsed all Centre B patients into one key and gave each the
UNION of all Centre B med records (100%-on-all-groups bug). Fix: link by
accession_number -> patient_id directly (the real DLL bridge), using
survival_v09.patient_id (authoritative, all centers) and supplementing from
dicoms.PatientID only for med accessions outside the cohort (Centre C / Centre A).
Scan date now comes from outcomes.date with dicoms.StudyDate as fallback
(StudyDate is missing for many Centre B scans).

For each scan, for 4 groups (Steroids / 5-ASA / IMM / Advanced Therapy):
  ever_before, active (at imaging), n_courses_before, total_days_before. 16 features.
"""
import sqlite3
import pandas as pd
import numpy as np

DB        = "/path/to/registry_db/epiirn_150626.db"
SURV_V09  = "/path/to/data/Phase9_V21/survival/survival_v09.csv"
OUT       = "/path/to/data/Phase9_V21/data/med_features_per_scan_fixed.csv"

GROUPS = ["Steroids", "5-ASA", "IMM", "Advanced Therapy"]
GROUP_TAG = {"Steroids": "steroid_rx", "5-ASA": "asa", "IMM": "imm",
             "Advanced Therapy": "advanced"}


def canon_pid(x):
    """Canonical patient id string: 'ID_REDACTED_05.0' and 'ID_REDACTED_05' -> 'ID_REDACTED_05'."""
    if pd.isna(x):
        return None
    s = str(x)
    try:
        return str(int(float(s)))
    except (ValueError, OverflowError):
        return s


def merge_overlapping(spans):
    if not spans:
        return []
    spans = sorted(spans)
    out = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def main():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)

    surv = pd.read_csv(SURV_V09)
    surv["accession_number"] = surv["accession_number"].astype(str)
    surv["pid"] = surv["patient_id"].map(canon_pid)
    print(f"cohort: {len(surv)} scans, {surv.pid.nunique()} patients")

    accs = surv["accession_number"].unique().tolist()
    ph = ",".join("?" * len(accs))
    # scan date: outcomes.date primary, dicoms.StudyDate fallback
    oc = pd.read_sql(f"SELECT accession_number, date FROM outcomes WHERE accession_number IN ({ph})",
                     con, params=accs)
    oc["accession_number"] = oc["accession_number"].astype(str)
    oc["odate"] = pd.to_datetime(oc["date"], errors="coerce", utc=True)
    dc = pd.read_sql(f"SELECT AccessionNumber, MIN(StudyDate) AS sd FROM dicoms "
                     f"WHERE AccessionNumber IN ({ph}) GROUP BY AccessionNumber", con, params=accs)
    dc["accession_number"] = dc["AccessionNumber"].astype(str)
    dc["sdate"] = pd.to_datetime(dc["sd"], errors="coerce", utc=True)
    surv = surv.merge(oc[["accession_number", "odate"]], on="accession_number", how="left") \
               .merge(dc[["accession_number", "sdate"]], on="accession_number", how="left")
    surv["imaging_date"] = surv["odate"].fillna(surv["sdate"]).dt.tz_localize(None)
    print(f"  imaging_date filled: {surv['imaging_date'].notna().sum()}/{len(surv)}")

    # accession -> canonical patient_id map (cohort accessions, all centers incl Centre B)
    acc2pid = dict(zip(surv["accession_number"], surv["pid"]))

    meds = pd.read_sql("SELECT * FROM medications", con)
    meds["accession_number"] = meds["accession_number"].astype(str)
    meds["start_date"] = pd.to_datetime(meds["start_date"], errors="coerce")
    meds["end_date"]   = pd.to_datetime(meds["end_date"], errors="coerce")
    print(f"  meds rows: {len(meds)}")

    # supplement acc2pid for med accessions outside the cohort, via dicoms non-null PatientID
    missing = [a for a in meds["accession_number"].unique() if a not in acc2pid]
    if missing:
        ph3 = ",".join("?" * len(missing))
        md = pd.read_sql(f"SELECT AccessionNumber, MIN(PatientID) AS pid FROM dicoms "
                         f"WHERE AccessionNumber IN ({ph3}) GROUP BY AccessionNumber", con, params=missing)
        for a, p in zip(md["AccessionNumber"].astype(str), md["pid"]):
            cp = canon_pid(p)
            if cp is not None and cp != "None":
                acc2pid[a] = cp
    meds["pid"] = meds["accession_number"].map(acc2pid)
    print(f"  med rows linked to a patient: {meds['pid'].notna().sum()}/{len(meds)} "
          f"({meds['pid'].nunique()} patients)")

    meds_by_pat = {}
    for _, r in meds.dropna(subset=["pid", "start_date", "end_date"]).iterrows():
        meds_by_pat.setdefault((r["pid"], r["group"]), []).append((r["start_date"], r["end_date"]))

    rows = []
    n_no_date = 0
    for _, scan in surv.iterrows():
        d_img = scan["imaging_date"]
        pid = scan["pid"]
        rec = {"accession_number": scan["accession_number"], "patient_id": scan["patient_id"]}
        if pd.isna(d_img) or pid is None:
            n_no_date += 1
            for g in GROUPS:
                tag = GROUP_TAG[g]
                for suf in ("ever_before", "active", "n_courses_before", "total_days_before"):
                    rec[f"med_{tag}_{suf}"] = np.nan
            rows.append(rec); continue
        for g in GROUPS:
            tag = GROUP_TAG[g]
            spans = meds_by_pat.get((pid, g), [])
            valid = [(s, e) for (s, e) in spans if s <= d_img]
            if not valid:
                rec[f"med_{tag}_ever_before"] = 0
                rec[f"med_{tag}_active"] = 0
                rec[f"med_{tag}_n_courses_before"] = 0
                rec[f"med_{tag}_total_days_before"] = 0
                continue
            merged = merge_overlapping(valid)
            rec[f"med_{tag}_ever_before"] = 1
            rec[f"med_{tag}_active"] = 1 if any(s <= d_img <= e for (s, e) in merged) else 0
            rec[f"med_{tag}_n_courses_before"] = len(merged)
            tot = 0
            for s, e in merged:
                end_eff = min(e, d_img)
                if end_eff >= s:
                    tot += (end_eff - s).days
            rec[f"med_{tag}_total_days_before"] = tot
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    con.close()
    print(f"\nWROTE {OUT}")
    print(f"  scans: {len(out)}  (no date/pid: {n_no_date})")

    # sanity: advanced-ever rate by center (Centre B must NOT be ~100%)
    cen = surv[["accession_number", "center"]]
    chk = out.merge(cen, on="accession_number", how="left")
    print("\n=== SANITY: med_advanced_ever_before rate by center ===")
    print(chk.groupby("center")["med_advanced_ever_before"].mean().round(3).to_string())
    print("=== all-4-groups rate by center (should be small, not ~1.0) ===")
    allcols = [f"med_{GROUP_TAG[g]}_ever_before" for g in GROUPS]
    chk["all4"] = (chk[allcols].fillna(0) > 0).all(axis=1)
    print(chk.groupby("center")["all4"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
