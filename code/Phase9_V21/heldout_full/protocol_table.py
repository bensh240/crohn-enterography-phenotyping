"""protocol_table.py - acquisition-protocol table by centre and modality (A14, R2.3, R4.m4) incl. the unsuitable
T2 series at centre B (D7). Read-only on the DB and the image stores; aggregates only.

Series actually used:
  MR T2: the original NIfTI cropped by Phase6 crop_niftis.py is /path/to/mre_nifti/AutoSegmentation/<acc>/<SeriesInstanceUID>.nii.gz
         (crop_niftis took the first *.nii.gz in that folder; folders with more than one file are counted and reported)
  CT   : scripts/preprocess_ct.py pick_series() on the DB the CT preprocessing used (epiirn_v0.0.6.db)
Header fields of that series from `dicoms`: Manufacturer, ManufacturerModelName, MagneticFieldStrength, SliceThickness,
SpacingBetweenSlices, sitk spacing / size, ImageOrientationPatient, SeriesDescription.
Series-description classes (keyword rules, case-insensitive) for D7: perianal ("ANUS", "PERIANAL", "FISTULA", "PELVI"),
STIR ("STIR", "TIRM"), localizer ("LOC", "SCOUT", "SURVEY"), bSSFP ("TRUFI", "FIESTA", "BFFE", "B-TFE", "BTFE", "SSFP").

  python heldout_full/protocol_table.py      (Argus01, crohn_vlm, CPU)
Writes heldout_full/protocol_table.json and protocol_table.md (counts and medians only).
"""
import glob
import json
import os
import re
import sqlite3
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from groups import stage1_table, norm  # noqa: E402

AUTOSEG = "/path/to/mre_nifti/AutoSegmentation"
DB = "/path/to/registry_db/epiirn_150626.db"
DB_CT = "/path/to/registry_db/OldDatabases/epiirn_v0.0.6.db"  # preprocess_ct.py DB_PATH is stale (moved)
SURV = "/path/to/data/Phase9_V21/clean_cd/v3_outcomes/phase2_survival_cd_from_master_v3.csv"
CLASSES = {"perianal": r"ANUS|PERIANAL|FISTULA|PELVI", "stir": r"STIR|TIRM", "localizer": r"LOC|SCOUT|SURVEY",
           "bssfp": r"TRUFI|FIESTA|BFFE|B-TFE|BTFE|SSFP"}

s1 = stage1_table()
surv = set(norm(pd.read_csv(SURV, usecols=["accession_number"], dtype=str).accession_number))
s1["in_stage2"] = s1.acc.isin(surv)

# ---- MR T2 series UID from the AutoSegmentation folder
uid, n_nii = {}, {}
for acc in s1.loc[s1["mod"] == "mr", "acc"]:
    fs = sorted(glob.glob(f"{AUTOSEG}/{acc}/*.nii.gz"))
    n_nii[acc] = len(fs)
    if fs:
        uid[acc] = os.path.basename(fs[0])[: -len(".nii.gz")]
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
cols = ("SeriesInstanceUID, AccessionNumber, Manufacturer, ManufacturerModelName, MagneticFieldStrength, SliceThickness, "
        "SpacingBetweenSlices, sitk_spacing_0, sitk_spacing_1, sitk_spacing_2, sitk_size_0, sitk_size_1, sitk_size_2, "
        "ImageOrientationPatient, SeriesDescription, ProtocolName")
mr = pd.read_sql(f"SELECT {cols} FROM dicoms WHERE Modality='MR'", con)
con.close()
mr = mr.drop_duplicates("SeriesInstanceUID").set_index("SeriesInstanceUID")

# ---- CT series from pick_series
import preprocess_ct as pct  # noqa: E402
conn = sqlite3.connect(f"file:{DB_CT}?mode=ro", uri=True)
ct_rel = {}
for acc in s1.loc[s1["mod"] == "ct", "acc"]:
    rel, _ = pct.pick_series(conn, acc)
    ct_rel[acc] = rel
ct = pd.read_sql(f"SELECT relpath, {cols} FROM dicoms WHERE Modality='CT' AND relpath IS NOT NULL", conn)
conn.close()
ct = ct.drop_duplicates("relpath").set_index("relpath")


def plane(iop):
    try:
        v = np.array([float(x) for x in re.split(r"[\\\[\],\s]+", str(iop)) if x != ""])[:6]
        n = np.abs(np.cross(v[:3], v[3:]))
        return ["sagittal", "coronal", "axial"][int(np.argmax(n))]
    except Exception:
        return "unknown"


rows = []
for r in s1.itertuples():
    rec = {"acc": r.acc, "mod": r._asdict()["mod"], "centre": r.centre, "in_stage2": r.in_stage2}
    if rec["mod"] == "mr":
        rec["n_nii"] = n_nii.get(r.acc, 0)
        h = mr.loc[uid[r.acc]] if r.acc in uid and uid[r.acc] in mr.index else None
    else:
        rel = ct_rel.get(r.acc)
        h = ct.loc[rel] if rel is not None and rel in ct.index else None
    rec["header_found"] = h is not None
    if h is not None:
        rec.update({"vendor": str(h.Manufacturer), "model": str(h.ManufacturerModelName), "field": h.MagneticFieldStrength,
                    "thk": h.SliceThickness, "sbs": h.SpacingBetweenSlices, "px": h.sitk_spacing_0,
                    "nz": h.sitk_size_2, "plane": plane(h.ImageOrientationPatient), "desc": str(h.SeriesDescription)})
        for c, pat in CLASSES.items():
            rec[f"is_{c}"] = bool(re.search(pat, rec["desc"].upper()))
    rows.append(rec)
P = pd.DataFrame(rows)


def q(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return None if s.empty else [round(float(s.median()), 2), round(float(s.quantile(.25)), 2), round(float(s.quantile(.75)), 2)]


out = {"definition": __doc__.split("\n\n")[1], "groups": {}}
for pop in ("stage1", "stage2"):
    D = P if pop == "stage1" else P[P.in_stage2]
    out["groups"][pop] = {}
    for (c, m), g in D.groupby(["centre", "mod"]):
        gh = g[g.header_found]
        e = {"exams": int(len(g)), "header_found": int(len(gh)),
             "vendor": gh.vendor.str.upper().value_counts().to_dict(), "model": gh.model.value_counts().head(8).to_dict(),
             "slice_thickness_mm": q(gh.thk), "spacing_between_slices_mm": q(gh.sbs), "inplane_pixel_mm": q(gh.px),
             "n_slices": q(gh.nz), "plane": gh.plane.value_counts().to_dict()}
        if m == "mr":
            e["field_T"] = pd.to_numeric(gh.field, errors="coerce").round(1).value_counts().to_dict()
            e["autoseg_folders_with_gt1_nii"] = int((g.n_nii > 1).sum())
        e["series_class_counts"] = {c2: int(gh[f"is_{c2}"].sum()) for c2 in CLASSES}
        e["series_description_counts"] = gh.desc.str.upper().value_counts().head(60).to_dict()
        e["class_descriptions"] = {c2: gh.loc[gh[f"is_{c2}"], "desc"].str.upper().value_counts().to_dict() for c2 in CLASSES}
        out["groups"][pop][f"{c} / {m}"] = e
json.dump(out, open(f"{HERE}/protocol_table.json", "w"), indent=2, default=str)
lines = ["| population | centre / modality | exams | vendor | field (T) | slice thickness, mm | in-plane pixel, mm | slices | plane | perianal / STIR / localizer / bSSFP |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for pop, gs in out["groups"].items():
    for k, e in gs.items():
        sc = e["series_class_counts"]
        lines.append(f"| {pop} | {k} | {e['exams']} ({e['header_found']} with header) | {e['vendor']} | {e.get('field_T', '')} | "
                     f"{e['slice_thickness_mm']} | {e['inplane_pixel_mm']} | {e['n_slices']} | {e['plane']} | "
                     f"{sc['perianal']} / {sc['stir']} / {sc['localizer']} / {sc['bssfp']} |")
open(f"{HERE}/protocol_table.md", "w").write("medians [Q1, Q3]\n\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
