"""cpu_extra3.py - the remaining small analyses of the npj DM revision (26 Oct 2026). Read-only on every source.

  A29 (E3, R1.2, R2.4)  MR slice coverage: per MR exam of the 7,170 Stage-1 studies, the 16 T2 slices the model received
        (linspace(0, depth-1, 16, dtype=int) over the cropped NIfTI, as convert_maximal_to_png.extract_slices) against
        the slice spacing, the DICOM slice thickness and the bowel mask (AutoSegmentation nnU-Net seg, any label).
  A30 (R1.2, R4.m4)     T1 series per centre: how many MR exams had T1, series descriptions, plane of T1 vs T2
        (plane = largest component of the slice normal from dicoms.ImageOrientationPatient; NIfTI affine fallback).
  A31 (R1.2)            A16 by T1 plane: T1-off minus base detection on the test split (confirmed CD MR), per seed,
        for exams whose T1 is in the same plane as T2 vs a different plane.
  A32 (R2.3, R1.6)      protocol summary from dicoms for the series used: TR, TE, flip angle, echo train, slice thickness,
        spacing between slices, scanning sequence / variant / sequence name / series description, per centre.
  A33 (R2.3)            MR studies without a bowel mask: AutoSegmentation folders with / without a seg file; masks and
        crops for the MR Stage-1 studies.
  A34 (R4.5, A20)       agreement between the two label sources on the same MR exams: training labels (old all_preds
        extraction) vs current HSMP-BERT (hsmp_bert_labels.csv, max over duplicate rows, >= 1): agreement, Cohen kappa.
  A35 (R4.8)            bootstrap CI for the calibration ICI / E50 / E90 (5 years, fully nested, combined9), predictions
        fixed, 1,000 patient-clustered resamples; the point values must reproduce nested_full_img_cpu_A9.json.
  A36 (R2.3)            T2-T1 slice offsets for every MR exam with a T1 input (re-measure of measure_t2_t1_alignment.py):
        positions of the 16 sampled slices projected on the T2 slice normal; T1 from t1_source_path (NIfTI affine in RAS,
        or a DICOM series via SimpleITK in LPS converted to RAS).
  A37 (D1)              composition of the out_3T held-out group in the Stage-2 cohort (field per exam, groups.py rule).

  CROHN_OUTCOMES_VERSION=v3 python revision_extra/cpu_extra3.py [--only A29,...] [--limit N] [--out-dir D] [--procs P]
Writes clean_cd/v3_outcomes/revx_<A>.json (refuses to overwrite unless NFULL_OVERWRITE=1).
"""
import argparse
import ast
import glob
import json
import os
import sqlite3
import sys
import warnings
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

PH9 = "/path/to/code/Phase9_V21"
sys.path.insert(0, f"{PH9}/nested_full")
from stage2_common import (SYN, OUT_DIR, LAB10, LAB9, P9, C, OUTCOMES, load_surv, design, outcome_arrays,  # noqa: E402
                           nested_designs, cidx)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--only", default="A29,A30,A31,A32,A33,A34,A35,A36,A37")
ap.add_argument("--out-dir", default=OUT_DIR)
ap.add_argument("--limit", type=int, default=0, help="test run: first N exams in A29/A36")
ap.add_argument("--procs", type=int, default=8)
ap.add_argument("--nboot", type=int, default=1000)
a = ap.parse_args()
TODO = a.only.split(",")

SPLIT_TABLE = f"{SYN}/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv"
MASTER = "/path/to/data/Phase6_Binary_Classification/data_cropped_v3/master_db_maximal.json"
AUTOSEG = "/path/to/mre_nifti/AutoSegmentation"
DB = "/path/to/registry_db/epiirn_150626.db"
HSMP = f"{SYN}/data/hsmp_bert_labels.csv"
N = 16


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def out_path(k):
    return f"{a.out_dir}/revx_{k}.json"


for k in TODO:
    if os.path.exists(out_path(k)) and os.environ.get("NFULL_OVERWRITE") != "1":
        sys.exit(f"REFUSE: {out_path(k)} exists")
os.makedirs(a.out_dir, exist_ok=True)


def save(k, obj):
    obj = {"config": {"limit": a.limit, "split_table": SPLIT_TABLE}, **obj}
    json.dump(obj, open(out_path(k), "w"), indent=1, default=float)
    print(f"WROTE {k} -> {out_path(k)}", flush=True)


def q(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "q1": float(np.percentile(v, 25)),
            "q3": float(np.percentile(v, 75)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}


st = pd.read_csv(SPLIT_TABLE, low_memory=False)
st["accession_number"] = norm(st.accession_number)
st["modality"] = st.modality.str.strip().str.lower()   # split table writes MR / CT
assert st.accession_number.is_unique and len(st) == 7170 and set(st.modality) == {"mr", "ct"}
mr = st[st.modality == "mr"].reset_index(drop=True)
print("split table", len(st), "MR", len(mr), "CT", int((st.modality == "ct").sum()), flush=True)


def db_series(uids):
    """first non-null row per SeriesInstanceUID from dicoms (read-only)."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    cols = ["SeriesInstanceUID", "AccessionNumber", "Modality", "Manufacturer", "MagneticFieldStrength", "SeriesDescription",
            "ScanningSequence", "SequenceVariant", "SequenceName", "RepetitionTime", "EchoTime", "FlipAngle",
            "EchoTrainLength", "SliceThickness", "SpacingBetweenSlices", "ImageOrientationPatient"]
    d = pd.read_sql(f"SELECT {','.join(cols)} FROM dicoms", con)
    con.close()
    d = d[d.SeriesInstanceUID.isin(set(uids))]
    return d.groupby("SeriesInstanceUID").first()


def plane_from_iop(s):
    try:
        v = np.array(ast.literal_eval(str(s)), float)
        n = np.cross(v[:3], v[3:6])
        return ["sagittal", "coronal", "axial"][int(np.argmax(np.abs(n)))]
    except Exception:
        return None


def plane_from_affine(aff):
    n = aff[:3, 2] / np.linalg.norm(aff[:3, 2])
    return ["sagittal", "coronal", "axial"][int(np.argmax(np.abs(n)))]


def t1_info(path):
    """(plane, series description, source kind) of a T1 source: NIfTI affine or first DICOM header of a series folder.
    The axis order sagittal / coronal / axial is the same in RAS (NIfTI) and LPS (DICOM)."""
    import nibabel as nib
    import SimpleITK as sitk
    try:
        if path.endswith(".nii.gz") or path.endswith(".nii"):
            return plane_from_affine(nib.load(path).affine), "nifti (no description)", "nifti"
        if os.path.isdir(path):
            f = [x for x in sorted(glob.glob(os.path.join(path, "*"))) if os.path.isfile(x)]
            r = sitk.ImageFileReader(); r.SetFileName(f[0]); r.ReadImageInformation()
            n = np.array(r.GetDirection()).reshape(3, 3)[:, 2]
            desc = r.GetMetaData("0008|103e").strip() if r.HasMetaDataKey("0008|103e") else "missing"
            return ["sagittal", "coronal", "axial"][int(np.argmax(np.abs(n)))], desc, "dicom"
        return None, "source missing", "missing"
    except Exception as e:
        return None, f"fail: {type(e).__name__}", "fail"


# ------------------------------------------------------------------ A29 MR slice coverage
def cov_one(args):
    import nibabel as nib
    acc, t2path, thick = args
    rec = {"acc": acc}
    try:
        im = nib.load(t2path)
        depth = int(im.shape[2]); sp = float(np.linalg.norm(im.affine[:3, 2]))
        segs = sorted(glob.glob(f"{AUTOSEG}/{acc}/seg/*.nii.gz"))
        if not segs:
            return {**rec, "status": "no_mask", "depth": depth}
        m = np.asanyarray(nib.load(segs[0]).dataobj) > 0
        prof = m.reshape(-1, m.shape[2]).sum(0)          # voxels per slice along axis 2
        z0 = 0
        if m.shape[2] != depth:                          # crop also cut through-plane: replicate union_bbox(pad=10)
            zz = np.where(prof > 0)[0]; z0 = max(0, int(zz.min()) - 10)
            assert z0 + depth <= m.shape[2], "crop depth exceeds mask depth"
        prof = prof[z0:z0 + depth]
        idx = np.linspace(0, depth - 1, N, dtype=int)
        u = np.unique(idx); ms = np.where(prof > 0)[0]
        dist = (np.abs(ms[:, None] - u[None, :]).min(1) * sp) if len(ms) else np.array([np.nan])
        gaps = np.diff(u) * sp if len(u) > 1 else np.array([np.nan])
        return {**rec, "status": "ok", "depth": depth, "spacing_mm": sp, "thickness_mm": thick,
                "mask_depth_equal": bool(m.shape[2] == im.shape[2]), "n_unique_sampled": int(len(u)),
                "n_mask_slices": int(len(ms)), "frac_mask_slices_sampled": float(np.isin(ms, u).mean()) if len(ms) else np.nan,
                "frac_mask_voxels_on_sampled": float(prof[u].sum() / prof.sum()) if prof.sum() else np.nan,
                "gap_mm_median": float(np.median(gaps)), "gap_over_thickness": float(np.median(gaps) / thick) if thick else np.nan,
                "max_dist_mask_to_sampled_mm": float(np.nanmax(dist)), "mask_extent_mm": float((ms.max() - ms.min() + 1) * sp) if len(ms) else np.nan}
    except Exception as e:
        return {**rec, "status": f"fail: {type(e).__name__}: {e}"}


if "A29" in TODO:
    master = json.load(open(MASTER))
    rows = mr if not a.limit else mr.head(a.limit)
    jobs = [(r.accession_number, master[r.accession_number]["inputs"]["image_path"],
             float(r.slice_thickness_mm) if pd.notna(r.slice_thickness_mm) else None) for r in rows.itertuples()]
    with Pool(a.procs) as p:
        recs = p.map(cov_one, jobs, chunksize=8)
    df = pd.DataFrame(recs).merge(rows[["accession_number", "centre_code"]], left_on="acc", right_on="accession_number")
    ok = df[df.status == "ok"]
    keys = ["depth", "spacing_mm", "thickness_mm", "n_unique_sampled", "n_mask_slices", "frac_mask_slices_sampled",
            "frac_mask_voxels_on_sampled", "gap_mm_median", "gap_over_thickness", "max_dist_mask_to_sampled_mm", "mask_extent_mm"]
    res = {"status": dict(Counter(df.status.str.split(":").str[0])), "fails": df[df.status != "ok"][["acc", "status"]].head(20).to_dict("records"),
           "mask_depth_equal_share": float(ok.mask_depth_equal.mean()), "depth_lt_16": int((ok.depth < 16).sum()),
           "all": {k: q(ok[k]) for k in keys},
           "by_centre": {c: {k: q(g[k]) for k in keys} for c, g in ok.groupby("centre_code")}}
    print("A29", res["status"], "frac mask slices sampled", res["all"]["frac_mask_slices_sampled"].get("median"),
          "gap/thickness", res["all"]["gap_over_thickness"].get("median"), "max dist mm", res["all"]["max_dist_mask_to_sampled_mm"].get("median"), flush=True)
    save("A29", res)

# ------------------------------------------------------------------ A30 / A31 T1 per centre and plane
T1PLANE = None
if "A30" in TODO or "A31" in TODO:
    ser = db_series(set(mr.main_series_uid.dropna()) | set(mr.t1_series_uid.dropna()))
    mr2 = mr.copy()
    mr2["t2_plane"] = mr2.main_series_uid.map(ser.ImageOrientationPatient).map(plane_from_iop)
    has_t1 = mr2.t1_used.astype(str).str.lower().isin(["true", "1", "yes"])
    # T1 plane and description from the source the T1 PNGs were made from (NIfTI affine, or the first DICOM header of the
    # series folder); t1_series_uid is filled only for 479 exams, so dicoms cannot be used for all
    with Pool(a.procs) as p:
        info = p.map(t1_info, [str(x) if isinstance(x, str) else "" for x in mr2.loc[has_t1, "t1_source_path"]], chunksize=16)
    mr2["t1_plane"] = None; mr2["t1_desc"] = None; mr2["t1_src_kind"] = None
    mr2.loc[has_t1, "t1_plane"] = [x[0] for x in info]
    mr2.loc[has_t1, "t1_desc"] = [x[1] for x in info]
    mr2.loc[has_t1, "t1_src_kind"] = [x[2] for x in info]
    mr2["plane_match"] = np.where(mr2.t1_plane.isna(), None, mr2.t1_plane == mr2.t2_plane)
    T1PLANE = mr2.set_index("accession_number")[["t1_plane", "t2_plane", "plane_match"]]
    if "A30" in TODO:
        res = {"mr_exams": int(len(mr2)), "with_t1": int(has_t1.sum()),
               "t2_plane": dict(Counter(mr2.t2_plane.fillna("unknown"))),
               "t1_plane": dict(Counter(mr2.loc[has_t1, "t1_plane"].fillna("unknown"))),
               "t1_plane_differs_from_t2": int((mr2.loc[has_t1, "plane_match"] == False).sum()),  # noqa: E712
               "t1_source_kind": dict(Counter(mr2.loc[has_t1, "t1_src_kind"].fillna("none"))),
               "by_centre": {}}
        for c, g in mr2.groupby("centre_code"):
            h = g[g.t1_used.astype(str).str.lower().isin(["true", "1", "yes"])]
            res["by_centre"][c] = {"mr_exams": int(len(g)), "with_t1": int(len(h)),
                                   "t1_plane": dict(Counter(h.t1_plane.fillna("unknown"))),
                                   "t1_plane_by_source": dict(Counter(h.t1_src_kind.fillna("none") + ":" + h.t1_plane.fillna("unknown"))),
                                   "t1_plane_differs_from_t2": int((h.plane_match == False).sum()),  # noqa: E712
                                   "t1_series_description_top8": dict(Counter(h.t1_desc.fillna("unknown")).most_common(8))}
        print("A30", {c: (v["with_t1"], v["t1_plane_differs_from_t2"]) for c, v in res["by_centre"].items()}, flush=True)
        save("A30", res)

if "A31" in TODO:
    from sklearn.metrics import roc_auc_score
    te = pd.read_csv(f"{SYN}/data_clean_cd/test.csv", low_memory=False)
    te["accession_number"] = norm(te.accession_number)
    cd = te[(te.modality == "mr") & te.IBD_subtype.astype(str).str.contains("CD|Crohn", case=False, na=False)]
    cd = cd.merge(T1PLANE, left_on="accession_number", right_index=True, how="left")
    res = {"n_cd_mr_test": int(len(cd)), "groups": {}}
    PR = f"{SYN}/revision_extra/preds"

    def macro(df, preds):
        m = df[["accession_number"] + LAB10].merge(preds, on="accession_number", how="left", validate="one_to_one")
        out = []
        for l in LAB10:
            y = pd.to_numeric(m[l], errors="coerce"); ok = y.notna()
            if y[ok].nunique() == 2:
                out.append(roc_auc_score(y[ok].astype(int), m.loc[ok, f"pred_{l}"]))
        return float(np.mean(out)), len(out)

    for grp, sel in (("all", cd.index == cd.index), ("same_plane", cd.plane_match == True),  # noqa: E712
                     ("different_plane", cd.plane_match == False), ("no_t1_or_unknown", cd.plane_match.isna())):  # noqa: E712
        g = cd[sel]; d = {"n": int(len(g))}
        if len(g) >= 20:
            for s in (42, 43, 44):
                b = pd.read_csv(f"{PR}/base16/seed_{s}_test_mr.csv", dtype={"accession_number": str})
                o = pd.read_csv(f"{PR}/t1off/seed_{s}_test_mr.csv", dtype={"accession_number": str})
                b["accession_number"] = norm(b.accession_number); o["accession_number"] = norm(o.accession_number)
                mb, nl = macro(g, b); mo, _ = macro(g, o)
                d[f"seed_{s}"] = {"base16": mb, "t1off": mo, "delta": mo - mb, "n_labels": nl}
            d["delta_mean"] = float(np.mean([d[f"seed_{s}"]["delta"] for s in (42, 43, 44)]))
        res["groups"][grp] = d
    print("A31", {k: (v["n"], round(v.get("delta_mean", np.nan), 4)) for k, v in res["groups"].items()}, flush=True)
    save("A31", res)

# ------------------------------------------------------------------ A32 protocol summary
if "A32" in TODO:
    ser = db_series(set(st.main_series_uid.dropna()) | set(st.t1_series_uid.dropna()))
    num = ["RepetitionTime", "EchoTime", "FlipAngle", "EchoTrainLength", "SliceThickness", "SpacingBetweenSlices"]
    cat = ["Manufacturer", "MagneticFieldStrength", "ScanningSequence", "SequenceVariant", "SequenceName", "SeriesDescription"]
    res = {}
    for kind, uidcol, mod in (("mr_t2", "main_series_uid", "mr"), ("mr_t1", "t1_series_uid", "mr"), ("ct", "main_series_uid", "ct")):
        sub = st[(st.modality == mod) & st[uidcol].notna()]
        s = ser.reindex(sub[uidcol].values); s["centre"] = sub.centre_code.values
        res[kind] = {"n_series": int(len(sub)), "found_in_dicoms": int(s.Modality.notna().sum()), "by_centre": {}}
        for c, g in s.groupby("centre"):
            r = {"n": int(len(g))}
            for k in num:
                r[k] = q(pd.to_numeric(g[k], errors="coerce"))
            for k in cat:
                r[k] = dict(Counter(g[k].fillna("missing").astype(str)).most_common(6))
            res[kind]["by_centre"][c] = r
    print("A32", {k: (v["n_series"], v["found_in_dicoms"]) for k, v in res.items()}, flush=True)
    save("A32", res)

# ------------------------------------------------------------------ A33 masks
if "A33" in TODO:
    folders = [d for d in os.listdir(AUTOSEG) if os.path.isdir(f"{AUTOSEG}/{d}")]
    with_seg = [d for d in folders if glob.glob(f"{AUTOSEG}/{d}/seg/*.nii.gz")]
    master = json.load(open(MASTER))
    mr_has_mask = mr.accession_number.isin(set(with_seg))
    mr_has_crop = mr.accession_number.map(lambda x: x in master and os.path.exists(master[x]["inputs"]["image_path"]))
    res = {"autoseg_folders": len(folders), "with_seg_file": len(with_seg), "without_seg_file": len(folders) - len(with_seg),
           "master_db_maximal_studies": len(master),
           "mr_stage1": int(len(mr)), "mr_stage1_with_mask": int(mr_has_mask.sum()), "mr_stage1_with_crop": int(mr_has_crop.sum()),
           "note": "an MR study without a mask never got a crop and could not enter the dataset; studies never sent to segmentation are not counted here"}
    print("A33", res, flush=True)
    save("A33", res)

# ------------------------------------------------------------------ A34 label agreement
if "A34" in TODO:
    from sklearn.metrics import cohen_kappa_score
    CSV_COL = {   # verbatim from scripts/build_v21_dataset.py CSV_COL (not imported: module-level code)
        "ileum_inflammation": "Ileum_Inflam_0_1_2_3", "ileum_wall_enhancement": "Ileum_wall_enhancement_0_1",
        "ileum_wall_thickness": "Ileum_wall_thickness_0_1", "ileum_dwi": "Ileum_dwi_0_1",
        "ileum_stenosis": "Ileum_stenosis_0_1", "ileum_pre_stenotic_dil": "Ileum_pre_stenotic_dil_0_1",
        "ileum_comb_sign": "Ileum_combsign_0_1", "ileum_fistula": "Ileum_fistula_0_1",
        "colon_inflammation": "Colon_Inflam_0_1_2_3", "ileum_mesenteric_edema": "Ileum_mesenteric_edemaORfat_stranding_0_1"}
    usecols = ["accession_number"] + [CSV_COL[l] for l in LAB10]
    h = pd.read_csv(HSMP, usecols=usecols, dtype={"accession_number": str}, low_memory=False)
    h["accession_number"] = norm(h.accession_number)
    for l in LAB10:
        h[l] = (pd.to_numeric(h[CSV_COL[l]], errors="coerce").fillna(0) >= 1).astype(int)
    h = h.groupby("accession_number")[LAB10].max()
    m = mr.merge(h, left_on="accession_number", right_index=True, how="inner", suffixes=("", "_h"))
    res = {"mr_stage1": int(len(mr)), "with_hsmp_row": int(len(m)), "per_finding": {}}
    for scope, g in (("all_mr", m), ("prognostic_mr", m[m.in_prognosis_cohort.astype(str).str.lower().isin(["true", "1"])])):
        rr = {}
        for l in LAB10:
            x = pd.to_numeric(g[f"report_{l}"], errors="coerce"); y = g[l]
            ok = x.notna(); x = x[ok].astype(int); y = y[ok].astype(int)
            rr[l] = {"n": int(ok.sum()), "prev_training": float(x.mean()), "prev_hsmp": float(y.mean()),
                     "agreement": float((x == y).mean()), "kappa": float(cohen_kappa_score(x, y)),
                     "pos_both": int(((x == 1) & (y == 1)).sum()), "train_only": int(((x == 1) & (y == 0)).sum()),
                     "hsmp_only": int(((x == 0) & (y == 1)).sum())}
        res["per_finding"][scope] = rr
    print("A34 kappa", {l: round(v["kappa"], 3) for l, v in res["per_finding"]["all_mr"].items()}, flush=True)
    save("A34", res)

# ------------------------------------------------------------------ A35 ICI bootstrap
if "A35" in TODO:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    raw = load_surv().reset_index(drop=True)
    designs = nested_designs(raw)
    H5 = 5.0

    def alpha_rule(cox, p):
        nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
        lo, hi = (5, 40) if p > 30 else (5, 15)
        cand = np.where((nnz >= lo) & (nnz <= hi))[0]
        return int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - (25 if p > 30 else 10))))

    def refit5(cols, o):   # identical to cpu_analyses.nested_refit(baseline=True)
        r = pd.Series(np.nan, index=raw.index); p5 = pd.Series(np.nan, index=raw.index)
        for k, (tr, te) in designs.items():
            etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
            oktr = np.isfinite(ttr) & (ttr > 0); okte = np.isfinite(tte) & (tte > 0)
            Xtr, Xte = design(tr, cols)[oktr], design(te, cols)[okte]
            mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
            cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200, fit_baseline_model=True)
            cox.fit((Xtr - mu) / sd, Surv.from_arrays(etr[oktr], ttr[oktr]))
            ai = alpha_rule(cox, Xtr.shape[1]); Z = (Xte - mu) / sd
            r.loc[te.index[okte]] = cox.predict(Z, alpha=cox.alphas_[ai])
            fns = cox.predict_survival_function(Z, alpha=cox.alphas_[ai])
            p5.loc[te.index[okte]] = [1.0 - float(fn(min(H5, fn.x[-1]))) for fn in fns]
        return r, p5

    def rcs_basis(x, knots):
        k = np.asarray(knots); kk = len(k)
        def p3(v): return np.maximum(v, 0) ** 3
        cols = [x]
        for j in range(kk - 2):
            cols.append((p3(x - k[j]) - p3(x - k[-2]) * (k[-1] - k[j]) / (k[-1] - k[-2])
                         + p3(x - k[-1]) * (k[-2] - k[j]) / (k[-1] - k[-2])) / (k[-1] - k[0]) ** 2)
        return np.column_stack(cols)

    def ici(e, t, pred5, fallback=False):   # identical flexible-calibration step of cpu_analyses.calib
        p = np.clip(pred5, 1e-6, 1 - 1e-6); cll = np.log(-np.log(1 - p))
        B = rcs_basis(cll, np.percentile(cll, [10, 50, 90]))
        dfb = pd.DataFrame(B, columns=[f"b{i}" for i in range(B.shape[1])]); dfb["T"] = t; dfb["E"] = e.astype(int)
        # 11 Nov 2026: same fallback as cpu_analyses.calib (smaller Newton step, then a small ridge penalty); used for
        # the point estimate, and for the bootstrap only in a subgroup whose point estimate needed it.
        from lifelines.exceptions import ConvergenceError
        ici.last = "default"
        try:
            cf = CoxPHFitter().fit(dfb, "T", "E")
        except ConvergenceError:
            if not fallback:
                raise
            try:
                cf = CoxPHFitter().fit(dfb, "T", "E", fit_options={"step_size": 0.25}); ici.last = "step_size 0.25"
            except ConvergenceError:
                cf = CoxPHFitter(penalizer=1e-3).fit(dfb, "T", "E"); ici.last = "ridge penalizer 1e-3"
        obs = 1.0 - cf.predict_survival_function(dfb.drop(columns=["T", "E"]), times=[H5]).to_numpy().ravel()
        err = np.abs(obs - p)
        return float(err.mean()), float(np.median(err)), float(np.percentile(err, 90))

    stored = json.load(open(f"{OUT_DIR}/nested_full_img_cpu_A9.json"))
    res = {}
    rng = np.random.RandomState(42)
    for o in OUTCOMES:
        r, p5 = refit5(P9 + C, o)
        e, t = outcome_arrays(raw, o); ok = np.isfinite(t) & (t > 0)
        e, t, pred5 = e[ok], t[ok], p5[ok].to_numpy()
        g = raw.patient_id.astype(str).to_numpy()[ok]; mod = raw.modality.to_numpy()[ok]; cen = raw.center.astype(str).to_numpy()[ok]
        groups = {"all": np.ones(len(e), bool), "mr": mod == "mr", "ct": mod == "ct"}
        if o == "surgery":
            for c in sorted(set(cen)):
                for m_ in ("mr", "ct"):
                    s = (cen == c) & (mod == m_)
                    if s.sum() >= 100 and e[s].sum() >= 20:
                        groups[f"{c}_{m_}"] = s
        res[o] = {}
        for name, s in groups.items():
            point = ici(e[s], t[s], pred5[s], fallback=True); mode = ici.last
            ref = stored[o].get(name, {}).get("ici")
            assert ref is None or abs(point[0] - ref) < 1e-9, f"{o} {name}: ICI {point[0]} != stored {ref}"
            u = np.unique(g[s]); ix = {x: np.where(g[s] == x)[0] for x in u}
            es, ts, ps = e[s], t[s], pred5[s]
            boots = []
            for _ in range(a.nboot):
                kk = np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)])
                if es[kk].sum() < 5:
                    continue
                try:
                    boots.append(ici(es[kk], ts[kk], ps[kk], fallback=(mode != "default")))
                except Exception:
                    pass
            b = np.array(boots)
            res[o][name] = {"n": int(s.sum()), "events": int(e[s].sum()), "ici": point[0], "e50": point[1], "e90": point[2],
                            "ici_ci": [float(np.percentile(b[:, 0], 2.5)), float(np.percentile(b[:, 0], 97.5))],
                            "e90_ci": [float(np.percentile(b[:, 2], 2.5)), float(np.percentile(b[:, 2], 97.5))],
                            "n_boot": int(len(b)), "stored_ici": ref, **({} if mode == "default" else {"flexible_fit": mode})}
            print(f"A35 {o} {name}: ICI {point[0]:.4f} {np.round(res[o][name]['ici_ci'], 4).tolist()} (stored {ref})", flush=True)
    save("A35", res)

# ------------------------------------------------------------------ A36 T2-T1 offsets
def off_one(args):
    import nibabel as nib
    import SimpleITK as sitk
    acc, t2path, t1path = args
    rec = {"acc": acc}
    try:
        im2 = nib.load(t2path); sh2 = im2.shape[:3]; A2 = im2.affine
        n2 = A2[:3, 2] / np.linalg.norm(A2[:3, 2])
        i2 = np.linspace(0, sh2[2] - 1, N, dtype=int)
        p2 = (A2 @ np.stack([np.full(N, sh2[0] / 2), np.full(N, sh2[1] / 2), i2, np.ones(N)]))[:3].T
        if t1path.endswith(".nii.gz") or t1path.endswith(".nii"):
            im1 = nib.load(t1path); sh1 = im1.shape[:3]; A1 = im1.affine
            i1 = np.linspace(0, sh1[2] - 1, N, dtype=int)
            p1 = (A1 @ np.stack([np.full(N, sh1[0] / 2), np.full(N, sh1[1] / 2), i1, np.ones(N)]))[:3].T
            n1 = A1[:3, 2] / np.linalg.norm(A1[:3, 2]); src = "nifti"
        else:
            rd = sitk.ImageSeriesReader(); names = rd.GetGDCMSeriesFileNames(t1path)
            if not names:
                for sid in rd.GetGDCMSeriesIDs(t1path):
                    names = rd.GetGDCMSeriesFileNames(t1path, sid)
                    if names:
                        break
            rd.SetFileNames(names); img = rd.Execute(); sz = img.GetSize()
            i1 = np.linspace(0, sz[2] - 1, N, dtype=int)
            lps = np.array([img.TransformContinuousIndexToPhysicalPoint((sz[0] / 2, sz[1] / 2, float(z))) for z in i1])
            p1 = lps * np.array([-1, -1, 1])            # LPS -> RAS
            d = np.array(img.GetDirection()).reshape(3, 3)[:, 2] * np.array([-1, -1, 1])
            n1 = d / np.linalg.norm(d); src = "dicom"
        pl = lambda v: ["sagittal", "coronal", "axial"][int(np.argmax(np.abs(v)))]   # same axis order in RAS and LPS
        s2, s1 = p2 @ n2, p1 @ n2
        off = np.abs(s2 - s1)
        lo2, hi2, lo1, hi1 = s2.min(), s2.max(), s1.min(), s1.max()
        span2 = hi2 - lo2
        return {**rec, "status": "ok", "src": src, "t2_plane_geom": pl(n2), "t1_plane_geom": pl(n1),
                "same_plane": bool(pl(n2) == pl(n1)), "tilt_deg": float(np.degrees(np.arccos(np.clip(abs(n2 @ n1), 0, 1)))),
                "off_mean_mm": float(off.mean()), "off_max_mm": float(off.max()),
                "t1_covers_t2_range": float(max(0.0, min(hi2, hi1) - max(lo2, lo1)) / span2) if span2 > 0 else np.nan,
                "t2_spacing_mm": float(np.linalg.norm(A2[:3, 2]))}
    except Exception as e:
        return {**rec, "status": f"fail: {type(e).__name__}: {e}"}


if "A36" in TODO:
    master = json.load(open(MASTER))
    sys.path.insert(0, "/path/to/code/Phase6_Binary_Classification/scripts/data")
    rows = mr[mr.t1_used.astype(str).str.lower().isin(["true", "1", "yes"])]
    rows = rows if not a.limit else rows.head(a.limit)
    jobs = []
    for r in rows.itertuples():
        p = str(r.t1_source_path).strip() if isinstance(r.t1_source_path, str) else ""
        if not (p and os.path.exists(p)):
            import process_t1_to_png as p1
            p, _ = p1.find_t1_source(r.accession_number)
        jobs.append((r.accession_number, master[r.accession_number]["inputs"]["image_path"], p))
    with Pool(a.procs) as pool:
        recs = pool.map(off_one, jobs, chunksize=4)
    df = pd.DataFrame(recs).merge(rows[["accession_number", "centre_code"]], left_on="acc", right_on="accession_number")
    if T1PLANE is not None:
        df = df.merge(T1PLANE, left_on="acc", right_index=True, how="left")
    okall = df[df.status == "ok"]
    ok = okall[okall.same_plane]          # slice-index offsets are only meaningful when T1 and T2 share the plane
    keys = ["off_mean_mm", "off_max_mm", "t1_covers_t2_range", "tilt_deg"]
    res = {"n_with_t1": int(len(rows)), "status": dict(Counter(df.status.str.split(":").str[0])),
           "fails": df[df.status != "ok"][["acc", "status"]].head(20).to_dict("records"),
           "src": dict(Counter(okall.src)), "same_plane": int(len(ok)), "different_plane": int((~okall.same_plane).sum()),
           "different_plane_by_centre": {c: int((~g.same_plane).sum()) for c, g in okall.groupby("centre_code")},
           "plane_pairs": dict(Counter(okall.t2_plane_geom + "->" + okall.t1_plane_geom)),
           "note": "offsets over same-plane pairs only; in different-plane pairs T1 slice i is orthogonal to T2 slice i",
           "all": {k: q(ok[k]) for k in keys},
           "by_centre": {c: {k: q(g[k]) for k in keys} for c, g in ok.groupby("centre_code")}}
    if "plane_match" in okall:   # cross-check: plane from A30 (source header) vs plane from the volume geometry here
        res["plane_check_vs_A30"] = dict(Counter((okall.plane_match.astype(str) + "/" + okall.same_plane.astype(str))))
    print("A36", res["status"], "off_mean median", res["all"]["off_mean_mm"].get("median"), "off_max median", res["all"]["off_max_mm"].get("median"), flush=True)
    save("A36", res)

# ------------------------------------------------------------------ A37 out_3T composition
if "A37" in TODO:
    sys.path.insert(0, f"{PH9}/heldout_full")
    import groups as G
    s1 = G.stage1_table()
    raw = load_surv()
    s1["in_stage2"] = s1.acc.isin(set(norm(raw.accession_number)))
    sz = s1[(s1["mod"] == "mr") & s1.acc.str.match(r"^\d")]   # digits-only accession = Centre B (verified rule)
    grp = G.EXPERIMENTS["out_3T"]["test"](s1)
    res = {"rule": "out_3T test = MR exam with field 3.0 or mixed (all MR series of the exam)",
           "stage1_group": int(grp.sum()), "stage2_group": int((grp & s1.in_stage2).sum()),
           "stage2_field_counts_in_group": dict(Counter(s1.loc[grp & s1.in_stage2, "field"])),
           "stage2_centreB_mr_field_counts": dict(Counter(sz.loc[sz.in_stage2, "field"])),
           "stage1_field_counts_in_group": dict(Counter(s1.loc[grp, "field"]))}
    print("A37", res, flush=True)
    save("A37", res)
