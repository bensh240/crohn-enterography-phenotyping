#!/usr/bin/env python
"""Build per-scan lab features from labs_140626.csv (corrected file with lab_name).

CORRECTED LINKAGE (2026-06-21): previously linked scan/lab accessions to patients
via dicoms.PatientID, which is NULL for Centre B (anonymization) -> all Centre B patients
collapsed to one key and got the union of all Centre B labs. Fix: link by
accession_number -> patient_id directly (survival_v09.patient_id, authoritative,
all centers), supplementing from dicoms only for lab accessions outside the cohort.
Lab windows are quarter-based (disease_quarter vs imaging_quarter), so no calendar
date is involved.

imaging_quarter = -clinical_Time_to_index * 4. Windows: recent_4q = [iq-4, iq-1],
lifetime = all up to iq. Per lab x window: median(AVG), max(AVG),
n_high (sum num_of_high_pathological), n_tests. 20 labs x 2 x 4 = 160 features.
"""
import sqlite3
import pandas as pd
import numpy as np

LABS_CSV  = "/path/to/data/Phase9_V21/data/labs_140626.csv"
SURV_V09  = "/path/to/data/Phase9_V21/survival/survival_v09.csv"
DB        = "/path/to/registry_db/epiirn_150626.db"
OUT       = "/path/to/data/Phase9_V21/data/lab_features_per_scan_fixed.csv"

WINDOWS = {"recent_4q": (-4, -1), "lifetime": (-999, 0)}


def canon_pid(x):
    if pd.isna(x):
        return None
    s = str(x)
    try:
        return str(int(float(s)))
    except (ValueError, OverflowError):
        return s


def dicoms_acc2pid(con, accs):
    """accession -> canonical PatientID via dicoms, chunked, non-null only."""
    out = {}
    for i in range(0, len(accs), 900):
        chunk = accs[i:i + 900]
        ph = ",".join("?" * len(chunk))
        d = pd.read_sql(f"SELECT AccessionNumber, MIN(PatientID) AS pid FROM dicoms "
                        f"WHERE AccessionNumber IN ({ph}) GROUP BY AccessionNumber", con, params=chunk)
        for a, p in zip(d["AccessionNumber"].astype(str), d["pid"]):
            cp = canon_pid(p)
            if cp is not None and cp != "None":
                out[a] = cp
    return out


def main():
    print("loading labs...")
    labs = pd.read_csv(LABS_CSV, low_memory=False)
    labs["accession_number"] = labs["accession_number"].astype(str)
    labs["lab_name"] = labs["lab_name"].astype(str).str.upper().str.strip()
    LAB_NAMES = sorted(labs.lab_name.unique())
    print(f"  shape: {labs.shape}, distinct labs: {len(LAB_NAMES)}")

    surv = pd.read_csv(SURV_V09)
    surv["accession_number"] = surv["accession_number"].astype(str)
    surv["pid"] = surv["patient_id"].map(canon_pid)
    print(f"cohort: {len(surv)} scans, {surv.pid.nunique()} patients")

    # accession -> canonical patient_id (cohort accessions; all centers incl Centre B)
    acc2pid = dict(zip(surv["accession_number"], surv["pid"]))
    # supplement for lab accessions outside the cohort (via dicoms, non-null)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    missing = [a for a in labs["accession_number"].unique() if a not in acc2pid]
    if missing:
        acc2pid.update(dicoms_acc2pid(con, missing))
    con.close()

    labs["pid"] = labs["accession_number"].map(acc2pid)
    labs = labs.dropna(subset=["pid"])
    labs["disease_quarter"] = pd.to_numeric(labs["disease_quarter"], errors="coerce")
    print(f"  lab rows linked to a patient: {len(labs)} ({labs.pid.nunique()} patients)")

    surv["imaging_quarter"] = (-pd.to_numeric(surv["clinical_Time_to_index"], errors="coerce") * 4).round().astype("Int64")

    print("indexing labs by patient...")
    labs_idx = {pid: g for pid, g in labs.groupby("pid")}

    print("building features...")
    rows = []
    no_pid = 0; no_labs = 0
    for _, scan in surv.iterrows():
        rec = {"accession_number": scan["accession_number"], "patient_id": scan["patient_id"]}
        pid = scan["pid"]; iq = scan["imaging_quarter"]
        if pid is None or pd.isna(iq):
            no_pid += 1
            for lab in LAB_NAMES:
                for win in WINDOWS:
                    for suf in ("median", "max", "n_high", "n_tests"):
                        rec[f"lab_{lab}_{win}_{suf}"] = np.nan
            rows.append(rec); continue
        patient_labs = labs_idx.get(pid)
        if patient_labs is None or len(patient_labs) == 0:
            no_labs += 1
            for lab in LAB_NAMES:
                for win in WINDOWS:
                    for suf in ("median", "max", "n_high", "n_tests"):
                        rec[f"lab_{lab}_{win}_{suf}"] = np.nan
            rows.append(rec); continue
        iq = int(iq)
        for lab in LAB_NAMES:
            sub_all = patient_labs[patient_labs["lab_name"] == lab]
            for win_name, (lo, hi) in WINDOWS.items():
                lo_q, hi_q = iq + lo, iq + hi
                sub = sub_all[(sub_all["disease_quarter"] >= lo_q) & (sub_all["disease_quarter"] <= hi_q)]
                if len(sub) == 0:
                    rec[f"lab_{lab}_{win_name}_median"] = np.nan
                    rec[f"lab_{lab}_{win_name}_max"] = np.nan
                    rec[f"lab_{lab}_{win_name}_n_high"] = 0
                    rec[f"lab_{lab}_{win_name}_n_tests"] = 0
                else:
                    rec[f"lab_{lab}_{win_name}_median"] = float(sub["AVG"].median())
                    rec[f"lab_{lab}_{win_name}_max"] = float(sub["AVG"].max())
                    rec[f"lab_{lab}_{win_name}_n_high"] = int(sub["num_of_high_pathological"].fillna(0).sum())
                    rec[f"lab_{lab}_{win_name}_n_tests"] = int(sub["num_of_tests"].fillna(0).sum())
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"\nWROTE {OUT}")
    print(f"  scans: {len(out)}  no_pid: {no_pid}  no_labs_found: {no_labs}")

    # sanity: CRP coverage + median tests by center (Centre B must not look contaminated)
    chk = out.merge(surv[["accession_number", "center"]], on="accession_number", how="left")
    chk["has_crp"] = pd.to_numeric(chk.get("lab_CRP_lifetime_n_tests"), errors="coerce").fillna(0) > 0
    print("\n=== SANITY: has any CRP (lifetime) by center, + median CRP n_tests ===")
    g = chk.groupby("center").agg(has_crp=("has_crp", "mean"),
                                  med_crp_tests=("lab_CRP_lifetime_n_tests", "median"))
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
