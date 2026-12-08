# -*- coding: utf-8 -*-
"""Does the MR dual-branch input pair T2 and T1 slices at the same anatomical level? (READ-ONLY)

Both PNG pipelines take np.linspace(0, depth-1, 16) over THEIR OWN volume:
  T2 -> Phase6.../data/cropped_nifti/<acc>.nii.gz   (bowel-bbox cropped, crop_niftis.py)
  T1 -> /path/to/mre_nifti/{Singles,Singles2Final}/<acc>/t1_img.nii.gz  (no crop step)
The model concatenates the two branches per slice index, so index i must mean the same level.

GEOMETRY NOTE: in these volumes the slice axis (voxel index 2) does NOT map to world Z.
affine[:3,2] is roughly the world -Y direction. So we project world positions onto the
volume's own slice-normal n = affine[:3,2]/|affine[:3,2]| instead of reading a world axis.
"""
import os, csv, glob, sys
import numpy as np
import nibabel as nib

MASTER = "/path/to/data/Phase9_V21/clean_cd/master_clean_cd.csv"
T2_DIR = "/path/to/code/Phase6_Binary_Classification/data/cropped_nifti"
ORIG   = "/path/to/mre_nifti/AutoSegmentation"
T1_SRC = ["/path/to/mre_nifti/Singles", "/path/to/mre_nifti/Singles2Final"]
N = 16
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def sampled(path):
    """(offsets of the 16 sampled slices along the slice normal, normal, depth, shape)."""
    im = nib.load(path)
    shp = im.shape[:3]
    aff = im.affine
    k = aff[:3, 2]
    n = k / np.linalg.norm(k)
    idx = np.linspace(0, shp[2] - 1, N, dtype=int)
    vox = np.stack([np.full(N, shp[0] // 2), np.full(N, shp[1] // 2), idx, np.ones(N)])
    world = (aff @ vox)[:3].T                      # (16, 3)
    return world @ n, n, shp[2], shp


def find_t1(acc):
    for s in T1_SRC:
        p = os.path.join(s, acc, "t1_img.nii.gz")
        if os.path.exists(p):
            return p
    return None


accs = sorted({os.path.basename(r["image_dir"].rstrip("/"))
               for r in csv.DictReader(open(MASTER)) if r.get("modality") == "mr"})
print(f"MR accessions in clean CD master: {len(accs)}; sampling {LIMIT}")
accs = accs[:: max(1, len(accs) // LIMIT)][:LIMIT]

off_mean, off_max, overlap, span2s, span1s = [], [], [], [], []
crop_keeps_depth, crop_inplane, tilt, ok, skip = [], [], [], 0, {}

for a in accs:
    t2p, t1p = os.path.join(T2_DIR, f"{a}.nii.gz"), find_t1(a)
    if not os.path.exists(t2p) or not t1p:
        skip["missing"] = skip.get("missing", 0) + 1; continue
    try:
        s2, n2, d2, sh2 = sampled(t2p)
        s1, n1, d1, sh1 = sampled(t1p)
    except Exception as e:
        skip[type(e).__name__] = skip.get(type(e).__name__, 0) + 1; continue

    tilt.append(np.degrees(np.arccos(np.clip(abs(n2 @ n1), -1, 1))))
    off = np.abs(s2 - s1)
    off_mean.append(off.mean()); off_max.append(off.max())
    lo2, hi2, lo1, hi1 = s2.min(), s2.max(), s1.min(), s1.max()
    span2, span1 = hi2 - lo2, hi1 - lo1
    span2s.append(span2); span1s.append(span1)
    overlap.append(max(0.0, min(hi2, hi1) - max(lo2, lo1)) / span2 if span2 > 0 else np.nan)

    op = glob.glob(os.path.join(ORIG, a, "*.nii.gz"))
    if op:
        try:
            sho = nib.load(op[0]).shape[:3]
            crop_keeps_depth.append(1.0 if sho[2] == sh2[2] else 0.0)
            crop_inplane.append((sh2[0] * sh2[1]) / (sho[0] * sho[1]))
        except Exception:
            pass
    ok += 1


def q(v, name, unit=""):
    v = np.array([x for x in v if np.isfinite(x)])
    if not len(v):
        print(f"  {name}: n/a"); return
    print(f"  {name}: median {np.median(v):.1f}{unit}  IQR [{np.percentile(v,25):.1f}, "
          f"{np.percentile(v,75):.1f}]  p90 {np.percentile(v,90):.1f}  n={len(v)}")


print(f"\nmeasured {ok} studies; skipped {skip}")
q(tilt, "\nsanity: angle between the T2 and T1 slice normals", " deg")
print("\nQ1. Does the bowel crop change WHICH levels T2 samples?")
if crop_keeps_depth:
    print(f"  crop preserved the full slice count: {100*np.mean(crop_keeps_depth):.1f}% of studies (n={len(crop_keeps_depth)})")
q(np.array(crop_inplane) * 100, "  in-plane area kept by the crop", "%")
print("\nQ2. Are T2 slice i and T1 slice i at the same level?")
q(off_mean, "mean |offset| over the 16 slice indices", " mm")
q(off_max,  "worst-slice |offset|", " mm")
q(np.array(overlap) * 100, "% of the T2 sampled range that T1 also covers", "%")
q(span2s, "T2 sampled span", " mm")
q(span1s, "T1 sampled span", " mm")
