"""eval_ct_extra.py - summaries of the ct_ts_extra.py outputs (26 Oct 2026). Read-only.

  A39 (E3, R1.2, R2.4) CT slice coverage on the 170 production-test CTE studies (ct_ts/bowel_*.jsonl); the regenerated
        crop depth must equal the A15 crop depth of 24 Oct (same TotalSegmentator recipe).
  A40 (E1, R2.1)       IV contrast for the CT series without a contrast field in the header: aortic attenuation
        (ct_ts/aorta_*.jsonl; median HU inside the eroded aorta mask), threshold 100 HU (70 and 150 as sensitivity),
        checked on header-positive controls; then wall-enhancement detection AUC on contrast-enhanced CTE only vs all CTE:
        (a) fully nested out-of-fold predictions (outer models), confirmed-CD CT studies of the 7,170;
        (b) production test split, 3 seeds, confirmed-CD CT.
        AUC 95% CI by patient-clustered bootstrap (1,000).
Writes clean_cd/v3_outcomes/revx_A39.json, revx_A40.json (refuses to overwrite unless NFULL_OVERWRITE=1).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SYN = "/path/to/data/Phase9_V21"
OUT_DIR = f"{SYN}/clean_cd/v3_outcomes"
ap = argparse.ArgumentParser()
ap.add_argument("--ts-dir", default=f"{SYN}/revision_extra/ct_ts")
ap.add_argument("--out-dir", default=OUT_DIR)
ap.add_argument("--only", default="A39,A40")
a = ap.parse_args()
TODO = a.only.split(",")
for k in TODO:
    p = f"{a.out_dir}/revx_{k}.json"
    if os.path.exists(p) and os.environ.get("NFULL_OVERWRITE") != "1":
        sys.exit(f"REFUSE: {p} exists")


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def q(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return {"n": int(len(v)), "median": float(np.median(v)), "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75)),
            "min": float(v.min()), "max": float(v.max())} if len(v) else {"n": 0}


def jl(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows += [json.loads(x) for x in open(f) if x.strip()]
    return pd.DataFrame(rows)


def save(k, obj):
    json.dump(obj, open(f"{a.out_dir}/revx_{k}.json", "w"), indent=1, default=float)
    print(f"WROTE {k}", flush=True)


if "A39" in TODO:
    b = jl(f"{a.ts_dir}/bowel_*of*.jsonl")
    ok = b[b.status == "ok"]
    keys = ["depth_crop", "spacing_z_mm", "n_mask_slices", "frac_mask_slices_sampled", "frac_mask_voxels_on_sampled",
            "frac_mask_slices_in_sampled_range", "frac_mask_voxels_in_sampled_range", "gap_mm", "max_dist_mask_to_sampled_mm", "seconds"]
    res = {"n": int(len(b)), "ok": int(len(ok)), "fails": b[b.status != "ok"][["accession_number", "status"]].to_dict("records"),
           "crop_depth_equals_a15": int((ok.depth_crop == ok.depth_a15).sum()), "crop_depth_compared": int(ok.depth_a15.notna().sum()),
           "summary": {k: q(ok[k]) for k in keys}}
    print("A39", {k: res[k] for k in ("n", "ok", "crop_depth_equals_a15", "crop_depth_compared")},
          "frac mask slices sampled", res["summary"]["frac_mask_slices_sampled"].get("median"), flush=True)
    save("A39", res)

if "A40" in TODO:
    au = jl(f"{a.ts_dir}/aorta_*of*.jsonl")
    ok = au[au.status == "ok"]
    res = {"n": int(len(au)), "ok": int(len(ok)), "fails": au[au.status != "ok"][["accession_number", "status"]].to_dict("records"),
           "hu_median_by_role": {r: q(g.hu_median) for r, g in ok.groupby("role")},
           "hu_median_by_role_vendor": {f"{r}|{v}": q(g.hu_median) for (r, v), g in ok.groupby(["role", "vendor"])}}
    ctrl = ok[ok.role == "control_header_iv"]
    nohdr = ok[ok.role == "no_header_contrast"]
    res["classification"] = {}
    for thr in (70, 100, 150):
        res["classification"][str(thr)] = {"controls_above": int((ctrl.hu_median >= thr).sum()), "controls_n": int(len(ctrl)),
                                           "no_header_above": int((nohdr.hu_median >= thr).sum()), "no_header_n": int(len(nohdr))}
    # contrast status for every CT series: header field, else aorta HU >= 100
    c = pd.read_csv(f"{SYN}/revision_extra/ct_contrast/ct_contrast_per_study.csv", dtype=str)
    c["accession_number"] = norm(c.accession_number)
    hdr = (c.ContrastBolusAgent.fillna("").str.strip() != "") | (c.ContrastBolusRoute.fillna("").str.upper().str.strip() == "IV")
    status = pd.Series(np.where(hdr, "header", "unknown"), index=c.accession_number)
    hu = nohdr.set_index("accession_number").hu_median
    status.loc[hu.index[hu >= 100]] = "aorta_hu"
    status.loc[hu.index[hu < 100]] = "no_contrast_by_hu"
    res["status_counts"] = status.value_counts().to_dict()
    enhanced = set(status.index[status.isin(["header", "aorta_hu"])])

    st = pd.read_csv(f"{SYN}/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv", low_memory=False)
    st["accession_number"] = norm(st.accession_number); st["modality"] = st.modality.str.lower()
    ct = st[(st.modality == "ct") & (st.IBD_subtype == "CD")].copy()
    ct["enhanced"] = ct.accession_number.isin(enhanced)
    lab = "report_ileum_wall_enhancement"

    def auc_ci(df, pcol, seed=42):
        y = pd.to_numeric(df[lab], errors="coerce"); okk = y.notna(); d = df[okk]; y = y[okk].astype(int).to_numpy()
        p = d[pcol].to_numpy(float); g = d.patient_id.astype(str).to_numpy()
        if len(np.unique(y)) < 2:
            return {"n": int(len(y)), "pos": int(y.sum())}
        u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}; rng = np.random.RandomState(seed); v = []
        for _ in range(1000):
            kk = np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)])
            if len(np.unique(y[kk])) == 2:
                v.append(roc_auc_score(y[kk], p[kk]))
        return {"n": int(len(y)), "pos": int(y.sum()), "auc": float(roc_auc_score(y, p)),
                "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}

    # (a) nested out-of-fold (outer model of each fold)
    sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
    from stage2_common import load_nested_preds
    oof = pd.concat([load_nested_preds(k, "outer") for k in range(5)]); oof["accession_number"] = norm(oof.accession_number)
    d = ct.merge(oof[["accession_number", "pred_ileum_wall_enhancement"]], on="accession_number", how="inner", validate="one_to_one")
    res["nested_oof"] = {"all_ct": auc_ci(d, "pred_ileum_wall_enhancement"),
                         "enhanced_only": auc_ci(d[d.enhanced], "pred_ileum_wall_enhancement"),
                         "not_enhanced": auc_ci(d[~d.enhanced], "pred_ileum_wall_enhancement")}
    # (b) production test split, 3 seeds
    te = ct[ct.split == "test"]
    res["test_seeds"] = {}
    for s in (42, 43, 44):
        p = pd.read_csv(f"{SYN}/predictions/heldout_full_img/prod/seed_{s}_test_ct.csv", dtype={"accession_number": str})
        p["accession_number"] = norm(p.accession_number)
        dt = te.merge(p[["accession_number", "pred_ileum_wall_enhancement"]], on="accession_number", how="inner", validate="one_to_one")
        res["test_seeds"][str(s)] = {"all_ct": auc_ci(dt, "pred_ileum_wall_enhancement"),
                                     "enhanced_only": auc_ci(dt[dt.enhanced], "pred_ileum_wall_enhancement"),
                                     "n_not_enhanced": int((~dt.enhanced).sum())}
    print("A40", res["status_counts"], res["classification"]["100"], {k: v.get("auc") for k, v in res["nested_oof"].items()}, flush=True)
    save("A40", res)
