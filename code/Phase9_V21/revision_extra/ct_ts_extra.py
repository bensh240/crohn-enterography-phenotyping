"""ct_ts_extra.py - TotalSegmentator on CT series for two revision analyses (26 Oct 2026). Read-only on all sources.

  --task bowel : the 170 production-test CTE studies. Re-runs the production crop exactly
                 (preprocess_ct_seg.segment_and_crop logic: TotalSegmentator fast, roi_subset small_bowel+colon,
                 union bbox + 10 voxels) but keeps the bowel mask profile, to measure slice coverage of the 16 slices
                 (preprocess_ct.sample_slices: linspace over the central 80% of the crop). Crop depth is checked
                 against the A15 manifest (depth_ct_crop) of 24 Oct.
  --task aorta : the CT series without any contrast field in the header (ct_contrast_per_study.csv: no
                 ContrastBolusAgent and Route != IV), plus 20 GE and 20 Philips series WITH header IV contrast as
                 positive controls. TotalSegmentator fast, roi_subset aorta; mean / median HU inside the eroded
                 aorta mask.
Series = the main_series_path of the 23 Oct split table (= pick_series of the CT preprocessing), loaded with
preprocess_ct.load_volume. Writes one JSON line per study to --out (default SYN/revision_extra/ct_ts/<task>_<i>of<n>.jsonl).
Masks are written to a temporary folder and deleted after each study.

  python revision_extra/ct_ts_extra.py --task bowel|aorta [--shard i/n] [--limit N] [--out FILE]
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

PH9 = "/path/to/code/Phase9_V21"
SYN = "/path/to/data/Phase9_V21"
SPLIT_TABLE = f"{SYN}/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv"
CONTRAST = f"{SYN}/revision_extra/ct_contrast/ct_contrast_per_study.csv"
A15 = f"{SYN}/revision_extra/a15_slices"
PAD = 10


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def study_list(task):
    st = pd.read_csv(SPLIT_TABLE, low_memory=False, usecols=["accession_number", "split", "modality", "vendor", "main_series_path"])
    st["accession_number"] = norm(st.accession_number)
    st["modality"] = st.modality.str.strip().str.lower()   # split table writes MR / CT
    ct = st[st.modality == "ct"]
    assert len(ct) == 1457, len(ct)
    if task == "bowel":
        return ct[ct.split == "test"].sort_values("accession_number").reset_index(drop=True)
    c = pd.read_csv(CONTRAST, dtype=str)
    c["accession_number"] = norm(c.accession_number)
    agent = c.ContrastBolusAgent.fillna("").str.strip() != ""
    iv = c.ContrastBolusRoute.fillna("").str.upper().str.strip() == "IV"
    none = c[~agent & ~iv].accession_number
    rng = np.random.RandomState(42)
    ctrl = []
    for v in ("GE", "PHILIPS"):
        pool = c[(agent | iv) & c.Manufacturer.str.upper().str.contains(v, na=False)].accession_number.sort_values().to_numpy()
        ctrl += list(rng.choice(pool, 20, replace=False))
    sel = ct[ct.accession_number.isin(set(none) | set(ctrl))].copy()
    sel["role"] = np.where(sel.accession_number.isin(set(none)), "no_header_contrast", "control_header_iv")
    return sel.sort_values("accession_number").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["bowel", "aorta"], required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, f"{PH9}/scripts")
    import SimpleITK as sitk
    import preprocess_ct as base
    from totalsegmentator.python_api import totalsegmentator
    from scipy.ndimage import binary_erosion

    import sqlite3
    folders = json.load(open(base.CONFIG_PATH))["folders"]
    conn = sqlite3.connect("file:/path/to/registry_db/OldDatabases/epiirn_v0.0.6.db?mode=ro", uri=True)  # DB of the CT preprocessing
    rows = study_list(a.task)
    print(f"{a.task}: {len(rows)} studies", flush=True)
    if a.limit:
        rows = rows.head(a.limit)
    si, sn = map(int, a.shard.split("/"))
    rows = rows.iloc[si::sn]
    out = a.out or f"{SYN}/revision_extra/ct_ts/{a.task}_{si}of{sn}.jsonl"
    if os.path.exists(out) and not a.limit:
        sys.exit(f"REFUSE: {out} exists")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    tmp = f"/tmp/ct_ts_{a.task}_{os.getpid()}"
    os.makedirs(tmp, exist_ok=True)
    a15 = {}
    if a.task == "bowel":
        for f in ("manifest_ct_0of2.json", "manifest_ct_1of2.json"):
            for r in json.load(open(f"{A15}/{f}")):
                a15[r["accession_number"]] = r.get("depth_ct_crop")
    with open(out, "w") as fo:
        for r in rows.itertuples():
            rec = {"accession_number": r.accession_number, "vendor": r.vendor}
            if a.task == "aorta":
                rec["role"] = r.role
            t0 = time.time()
            try:
                relpath, source = base.pick_series(conn, r.accession_number)      # as make_slices_a15.do_ct
                assert relpath is not None, "no usable axial series"
                assert relpath == str(r.main_series_path), f"series differs from split table: {relpath}"
                _, img = base.load_volume(os.path.join(str(folders[str(source).lower().strip()]), relpath))
                arr = sitk.GetArrayFromImage(img).astype(np.float32)        # (z, y, x) HU
                tin = f"{tmp}/in.nii.gz"; tout = f"{tmp}/seg"
                sitk.WriteImage(img, tin)
                if a.task == "bowel":
                    totalsegmentator(tin, tout, fast=True, quiet=True, roi_subset=["small_bowel", "colon"])
                    mask = np.zeros(arr.shape, bool)
                    for organ in ("small_bowel", "colon"):
                        p = f"{tout}/{organ}.nii.gz"
                        if os.path.exists(p):
                            m = sitk.GetArrayFromImage(sitk.ReadImage(p)) > 0
                            if m.shape == arr.shape:
                                mask |= m
                    zz = np.where(mask.any(axis=(1, 2)))[0]
                    assert len(zz), "no bowel"
                    z1, z2 = max(0, int(zz.min()) - PAD), min(arr.shape[0], int(zz.max()) + PAD)
                    depth = z2 - z1
                    prof = mask[z1:z2].reshape(depth, -1).sum(1)
                    lo, hi = int(0.10 * depth), int(0.90 * depth)
                    idx = np.unique(np.linspace(lo, max(lo, hi - 1), 16).round().astype(int))   # = base.sample_slices
                    ms = np.where(prof > 0)[0]
                    sp = float(img.GetSpacing()[2])
                    dist = np.abs(ms[:, None] - idx[None, :]).min(1) * sp
                    rec.update({"status": "ok", "depth_crop": int(depth), "depth_a15": a15.get(r.accession_number),
                                "depth_full": int(arr.shape[0]), "spacing_z_mm": sp,
                                "n_mask_slices": int(len(ms)), "frac_mask_slices_sampled": float(np.isin(ms, idx).mean()),
                                "frac_mask_voxels_on_sampled": float(prof[idx].sum() / prof.sum()),
                                "frac_mask_slices_in_sampled_range": float(((ms >= idx.min()) & (ms <= idx.max())).mean()),
                                "frac_mask_voxels_in_sampled_range": float(prof[idx.min():idx.max() + 1].sum() / prof.sum()),
                                "gap_mm": float(np.median(np.diff(idx)) * sp), "max_dist_mask_to_sampled_mm": float(dist.max())})
                else:
                    totalsegmentator(tin, tout, fast=True, quiet=True, roi_subset=["aorta"])
                    p = f"{tout}/aorta.nii.gz"
                    m = sitk.GetArrayFromImage(sitk.ReadImage(p)) > 0 if os.path.exists(p) else np.zeros(arr.shape, bool)
                    me = binary_erosion(m, iterations=2)
                    v = arr[me] if me.sum() >= 50 else arr[m]
                    assert v.size >= 50, f"aorta mask too small ({int(m.sum())} voxels)"
                    rec.update({"status": "ok", "aorta_voxels": int(m.sum()), "eroded_voxels": int(me.sum()),
                                "hu_mean": float(v.mean()), "hu_median": float(np.median(v)), "hu_p25": float(np.percentile(v, 25))})
            except Exception as e:
                rec["status"] = f"fail: {type(e).__name__}: {e}"
            finally:
                shutil.rmtree(f"{tmp}/seg", ignore_errors=True)
                if os.path.exists(f"{tmp}/in.nii.gz"):
                    os.remove(f"{tmp}/in.nii.gz")
            rec["seconds"] = round(time.time() - t0, 1)
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            print(json.dumps(rec), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":      # TotalSegmentator workers re-import the main module (spawn guard)
    main()
