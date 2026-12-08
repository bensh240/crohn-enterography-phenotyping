#!/usr/bin/env python
"""Build survival_v09.csv using OOF (5-fold) Stage-1 predictions.

Concatenates predictions/nestedcv/fold_{0..4}/a2_{mr,ct}_test.csv (each
patient appears once across the 5 test folds, no Stage-1 leakage), joins
with outcomes/clinical from the new EPIIRN DB, and writes a survival CSV
with the same schema as v08.
"""
import os, sqlite3, sys
import pandas as pd
import numpy as np

NESTED = "/path/to/data/Phase9_V21/predictions/nestedcv"
DB     = "/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db"
OUT    = "/path/to/data/Phase9_V21/survival/survival_v09.csv"
MAX_FU = 10.0

LABELS = ["ileum_inflammation","ileum_wall_enhancement","ileum_wall_thickness",
          "ileum_dwi","ileum_stenosis","ileum_pre_stenotic_dil","ileum_comb_sign",
          "ileum_fistula","colon_inflammation","ileum_mesenteric_edema"]
CONT_CLIN = ["Time_to_index","age_at_diagnosis","CCI_at_diagnosis",
             "disease_activity_5","SES_points","diagnostic_delay"]
OUTCOMES = [("surgery","1"), ("steroid","2"), ("biologic","3")]


def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def derive(t):
    v = num(t)
    if v is not None and v > 0: return v, 1, 0
    return MAX_FU, 0, (1 if v is not None and v < 0 else 0)


def load_oof():
    parts = []
    for i in range(5):
        for mod in ("mr","ct"):
            p = f"{NESTED}/fold_{i}/a2_{mod}_test.csv"
            d = pd.read_csv(p)
            d["modality"] = mod
            d["fold"] = i
            parts.append(d)
    oof = pd.concat(parts, ignore_index=True)
    oof["accession_number"] = oof["accession_number"].astype(str)
    print(f"loaded OOF: {len(oof)} rows ({oof.modality.value_counts().to_dict()})")
    return oof


def load_outcomes(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    cur = con.cursor()
    sel = [("o.accession_number", "accession_number"),
           ("COALESCE(r.patient_id, d.PatientID)", "patient_id"),
           ("o.source", "center"), ("o.sex", "sex")]
    for c in CONT_CLIN: sel.append((f"o.{c}", c))
    for _, code in OUTCOMES: sel.append((f'o."time_to_{code}.0"', f"time_to_{code}.0"))
    expr = ", ".join(f'{s} AS "{n}"' for s, n in sel)
    sql = (f"SELECT {expr} FROM outcomes o "
           "LEFT JOIN reports r ON r.accession_number = o.accession_number "
           "LEFT JOIN (SELECT AccessionNumber, MIN(PatientID) AS PatientID "
           "          FROM dicoms GROUP BY AccessionNumber) d "
           "       ON d.AccessionNumber = o.accession_number")
    rows = {}
    for r in cur.execute(sql).fetchall():
        d = {n: v for (_, n), v in zip(sel, r)}
        rows[str(d["accession_number"])] = d
    con.close()
    return rows


def main():
    oof = load_oof()
    outcomes = load_outcomes(DB)
    rows = []
    skipped = 0
    for _, p in oof.iterrows():
        acc = str(p["accession_number"])
        if acc not in outcomes:
            skipped += 1; continue
        o = outcomes[acc]
        rec = {"accession_number": acc,
               "patient_id": o.get("patient_id"),
               "modality": p["modality"],
               "center": (o.get("center") or "Unknown").strip(),
               "fold": int(p["fold"])}
        for L in LABELS: rec[f"pred_{L}"] = num(p.get(f"pred_{L}"))
        for c in CONT_CLIN: rec[f"clinical_{c}"] = num(o.get(c))
        rec["clinical_sex"] = 1.0 if str(o.get("sex","")).strip().upper().startswith("M") else 0.0
        for oc, code in OUTCOMES:
            dur, evt, had = derive(o.get(f"time_to_{code}.0"))
            rec[f"duration_{oc}"], rec[f"event_{oc}"] = dur, evt
            rec[f"clinical_had_{oc}_before" if oc!="biologic" else "clinical_had_biologic_switch_before"] = had
        rec["clinical_had_surgery_before"] = 1.0 if (num(o.get("time_to_1.0")) or 1) < 0 else 0.0
        rec["clinical_had_steroid_dep_before"] = 1.0 if (num(o.get("time_to_2.0")) or 1) < 0 else 0.0
        rec["clinical_had_biologic_switch_before"] = 1.0 if (num(o.get("time_to_3.0")) or 1) < 0 else 0.0
        rec["clinical_had_EIM_before"] = 0.0
        rec["clinical_had_perianal_before"] = 0.0
        rec["clinical_has_clinical"] = 1.0
        rows.append(rec)
    df = pd.DataFrame(rows)
    cols = (["accession_number","patient_id","modality","center","fold"] +
            [f"pred_{L}" for L in LABELS] +
            [f"clinical_{c}" for c in CONT_CLIN] +
            ["clinical_had_surgery_before","clinical_had_steroid_dep_before",
             "clinical_had_biologic_switch_before","clinical_had_EIM_before",
             "clinical_had_perianal_before","clinical_sex","clinical_has_clinical"] +
            [f"duration_{o}" for o,_ in OUTCOMES] +
            [f"event_{o}" for o,_ in OUTCOMES])
    df = df.reindex(columns=cols)
    df.to_csv(OUT, index=False)
    print(f"wrote: {len(df)} rows  (skipped no-outcome: {skipped})")
    print(f"by modality: {df.modality.value_counts().to_dict()}")
    print(f"by center: {df.center.value_counts().to_dict()}")
    print(f"events: surgery={int(df.event_surgery.sum())} (MR={int(df[df.modality=='mr'].event_surgery.sum())}, CT={int(df[df.modality=='ct'].event_surgery.sum())})")
    print(f"        steroid={int(df.event_steroid.sum())}, biologic={int(df.event_biologic.sum())}")
    print(f"OUT: {OUT}")


if __name__ == "__main__":
    main()
