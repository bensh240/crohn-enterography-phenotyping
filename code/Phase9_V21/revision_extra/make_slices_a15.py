"""make_slices_a15.py - A15 (E3, R1.2, R2.4): regenerate the production TEST studies with K = 16, 32, 64 slices.

Same preprocessing as the inputs of record, only the number of sampled slices changes:
  MR T2: Phase6.../scripts/data/convert_maximal_to_png.py extract_slices (cropped NIfTI from master_db_maximal.json,
         volume 1-99 percentile -> uint8, linspace(0, depth-1, K, dtype=int), rot90, grayscale PNG)
  MR T1: Phase6.../scripts/data/process_t1_to_png.py (source = t1_source_path of the 23.10 split table, else the
         script's own priority search; per-slice 1-99 percentile, NIfTI axis 2 / DICOM axis 0)
  CT:    Phase9_V21/scripts/preprocess_ct_seg.py (series = pick_series on epiirn_v0.0.6.db, the DB the CT preprocessing
         used, root from config.json folders[source], as process_accession; TotalSegmentator fast
         small_bowel+colon bbox + 10 voxels, HU window, K slices over the central 80%, 224 centre crop, RGB PNG)
K = 16 is regenerated as well and compared pixel-wise with the PNGs the model was trained/evaluated on
(match_t2 / match_t1 / match_ct in the manifest). Depth < K means repeated slices (recorded as depth).
READ-ONLY on all sources; writes only under --out.

  python revision_extra/make_slices_a15.py --part mr            (CPU, argus01/02)
  python revision_extra/make_slices_a15.py --part ct            (GPU for TotalSegmentator, argus01/02)
  add --shard i/n to split a part over n jobs; --limit N for a test run into a scratch --out
"""
import argparse
import json
import os
import shutil
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image

PH9 = "/path/to/code/Phase9_V21"
sys.path.insert(0, f"{PH9}/scripts")
SYN = "/path/to/data/Phase9_V21"
MASTER = "/path/to/data/Phase6_Binary_Classification/data_cropped_v3/master_db_maximal.json"
SPLIT_TABLE = f"{SYN}/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv"
KS = (16, 32, 64)
DB_CT = "/path/to/registry_db/OldDatabases/epiirn_v0.0.6.db"


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


# ---------------- MR T2: verbatim logic of convert_maximal_to_png.extract_slices, K as argument
def t2_slices(nifti_path, k):
    data = nib.load(nifti_path).get_fdata()
    p_low, p_high = np.percentile(data, (1, 99))
    data = np.clip(data, p_low, p_high)
    if p_high > p_low:
        data = (data - p_low) / (p_high - p_low) * 255.0
    data = data.astype(np.uint8)
    depth = data.shape[2]
    idx = np.linspace(0, depth - 1, k, dtype=int)
    return [Image.fromarray(np.rot90(data[:, :, i])).convert("L") for i in idx], depth


# ---------------- MR T1: verbatim logic of process_t1_to_png (per-slice normalisation)
def _t1_norm(sl):
    p1, p99 = np.percentile(sl, [1, 99])
    if p99 > p1:
        sl = np.clip(sl, p1, p99)
        return ((sl - p1) / (p99 - p1) * 255).astype(np.uint8)
    return np.zeros_like(sl, dtype=np.uint8)


def t1_slices(path, k):
    if path.endswith(".nii.gz") or path.endswith(".nii"):
        data = nib.load(path).get_fdata()
        if data.ndim == 4:
            data = data[:, :, :, 0]
        depth = data.shape[2]
        idx = np.linspace(0, depth - 1, k, dtype=int)
        return [Image.fromarray(_t1_norm(np.rot90(data[:, :, i]))) for i in idx], depth
    reader = sitk.ImageSeriesReader()
    names = reader.GetGDCMSeriesFileNames(path)
    if not names:
        for sid in reader.GetGDCMSeriesIDs(path):
            names = reader.GetGDCMSeriesFileNames(path, sid)
            if names:
                break
    reader.SetFileNames(names)
    data = sitk.GetArrayFromImage(reader.Execute())
    depth = data.shape[0]
    idx = np.linspace(0, depth - 1, k, dtype=int)
    return [Image.fromarray(_t1_norm(np.rot90(data[i, :, :]))) for i in idx], depth


def t1_source(acc, recorded):
    if isinstance(recorded, str) and recorded.strip() and os.path.exists(recorded.strip()):
        return recorded.strip()
    sys.path.insert(0, "/path/to/code/Phase6_Binary_Classification/scripts/data")
    import process_t1_to_png as p1
    path, _ = p1.find_t1_source(acc)
    return path


def same_pixels(new_imgs, old_dir, mode):
    old = sorted(f for f in os.listdir(old_dir) if f.endswith(".png"))
    if len(old) != len(new_imgs):
        return False
    return all(np.array_equal(np.asarray(im.convert(mode)), np.asarray(Image.open(os.path.join(old_dir, f)).convert(mode)))
               for im, f in zip(new_imgs, old))


def save(imgs, d):
    os.makedirs(d, exist_ok=True)
    for i, im in enumerate(imgs):
        im.save(os.path.join(d, f"slice_{i:02d}.png"))


def do_mr(rows, out, master):
    recs = []
    for _, r in rows.iterrows():
        acc = r.accession_number; rec = {"accession_number": acc, "modality": "mr"}
        try:
            src = master[acc]["inputs"]["image_path"]
            for k in KS:
                imgs, depth = t2_slices(src, k)
                if k == 16:
                    rec["match_t2"] = same_pixels(imgs, r.image_dir, "L")
                save(imgs, f"{out}/k{k}/img/{acc}")
            rec["depth_t2"] = depth
            t1dir = str(r.t1_dir) if isinstance(r.t1_dir, str) else ""
            rec["had_t1"] = bool(t1dir and os.path.isdir(t1dir) and len([f for f in os.listdir(t1dir) if f.endswith(".png")]) >= 16)
            if rec["had_t1"]:
                p = t1_source(acc, r.get("t1_source_path"))
                rec["t1_src"] = p
                for k in KS:
                    imgs, depth = t1_slices(p, k)
                    if k == 16:
                        rec["match_t1"] = same_pixels(imgs, t1dir, "L")
                    save(imgs, f"{out}/k{k}/t1/{acc}")
                rec["depth_t1"] = depth
            rec["status"] = "ok"
        except Exception as e:
            rec["status"] = f"fail: {type(e).__name__}: {e}"
        recs.append(rec); print(acc, rec.get("status"), rec.get("match_t2"), rec.get("match_t1"), flush=True)
    return recs


def do_ct(rows, out, tmp):
    import sqlite3
    import preprocess_ct as base
    import preprocess_ct_seg as seg
    os.makedirs(tmp, exist_ok=True)
    folders = json.load(open(base.CONFIG_PATH))["folders"]
    conn = sqlite3.connect(f"file:{DB_CT}?mode=ro", uri=True)
    recs = []
    for _, r in rows.iterrows():
        acc = r.accession_number; rec = {"accession_number": acc, "modality": "ct"}
        try:
            relpath, source = base.pick_series(conn, acc)
            assert relpath is not None, "no usable axial series"
            assert relpath == str(r.main_series_path), f"series differs from split table: {relpath}"
            _, vol_img = base.load_volume(os.path.join(str(folders[str(source).lower().strip()]), relpath))
            crop, msg = seg.segment_and_crop(vol_img, tmp, acc)
            vol = base.window_normalize(crop)
            rec["seg"] = msg; rec["depth_ct_crop"] = int(vol.shape[0])
            for k in KS:
                imgs = [base.center_crop_resize(sl) for sl in base.sample_slices(vol, k)]
                if k == 16:
                    rec["match_ct"] = same_pixels(imgs, r.image_dir, "RGB")
                save(imgs, f"{out}/k{k}/img/{acc}")
            rec["status"] = "ok"
        except Exception as e:
            rec["status"] = f"fail: {type(e).__name__}: {e}"
        recs.append(rec); print(acc, rec.get("status"), rec.get("match_ct"), rec.get("seg"), flush=True)
    conn.close()
    shutil.rmtree(tmp, ignore_errors=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["mr", "ct"], required=True)
    ap.add_argument("--out", default=f"{SYN}/revision_extra/a15_slices")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th study starting at i (parallel jobs)")
    a = ap.parse_args()
    test = pd.read_csv(f"{SYN}/data_clean_cd/test.csv", low_memory=False)
    test["accession_number"] = norm(test.accession_number)
    st = pd.read_csv(SPLIT_TABLE, low_memory=False, usecols=["accession_number", "main_series_path", "t1_source_path"])
    st["accession_number"] = norm(st.accession_number)
    rows = test[test.modality == a.part].merge(st, on="accession_number", how="left", validate="one_to_one")
    if a.limit:
        rows = rows.head(a.limit)
    si, sn = map(int, a.shard.split("/"))
    rows = rows.iloc[si::sn]
    man = f"{a.out}/manifest_{a.part}_{si}of{sn}.json"
    if os.path.exists(man) and not a.limit:
        sys.exit(f"REFUSE: {man} exists")
    os.makedirs(a.out, exist_ok=True)
    print(f"{a.part}: {len(rows)} test studies -> {a.out}", flush=True)
    if a.part == "mr":
        recs = do_mr(rows, a.out, json.load(open(MASTER)))
    else:
        recs = do_ct(rows, a.out, f"{a.out}/_tmp_seg_{os.getpid()}")
    json.dump(recs, open(man, "w"), indent=1)
    df = pd.DataFrame(recs)
    print("status ok:", int((df.status == "ok").sum()), "/", len(df))
    for c in ("match_t2", "match_t1", "match_ct"):
        if c in df:
            print(c, df[c].value_counts(dropna=False).to_dict())
    print("WROTE", man)


if __name__ == "__main__":
    main()
