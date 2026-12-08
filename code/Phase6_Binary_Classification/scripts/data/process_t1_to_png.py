"""
process_t1_to_png.py - Convert T1 post-contrast NIfTI/DICOM → 16 PNG slices
==============================================================================
Same preprocessing as T2:
  1. Load NIfTI or DICOM (using SimpleITK for DICOM)
  2. 16 evenly-spaced axial slices
  3. rot90 + 1-99 percentile normalization → uint8
  4. Save as PNG

Sources (priority order):
  1. /path/to/mre_nifti/Singles/{acc}/t1_img.nii.gz
  2. /path/to/mre_nifti/Singles2Final/{acc}/t1_img.nii.gz
  3. /path/to/mre_nifti/T1/{acc}/{series_uid}/*.nii.gz
  4. DICOM from argusdata3 (via t1_dicom_to_convert.json)

Output: /path/to/data/Phase6_Binary_Classification/t1_images/{acc}/

Usage:
  python -u process_t1_to_png.py
"""

import os
import json
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# === CONFIG ===
JSONL_DIR = "/path/to/data/Phase6_Binary_Classification/vlm_data_maximal"
OUTPUT_DIR = "/path/to/data/Phase6_Binary_Classification/t1_images"
DICOM_LIST = "/path/to/data/Phase6_Binary_Classification/multilabel_data/t1_dicom_to_convert.json"
T1_SOURCES = [
    "/path/to/mre_nifti/Singles",
    "/path/to/mre_nifti/Singles2Final",
]
T1_FALLBACK = "/path/to/mre_nifti/T1"
NUM_SLICES = 16

# Load DICOM conversion list
DICOM_MAP = {}
if os.path.exists(DICOM_LIST):
    with open(DICOM_LIST) as f:
        for item in json.load(f):
            DICOM_MAP[item["accession_number"]] = item["dicom_path"]
    print(f"Loaded {len(DICOM_MAP)} DICOM paths for conversion")


def find_t1_source(acc):
    """
    Find T1 data for an accession.
    Returns: (path, source_type) where source_type is 'nifti' or 'dicom'
    """
    # Priority 1: Singles dirs (t1_img.nii.gz)
    for src in T1_SOURCES:
        path = os.path.join(src, acc, "t1_img.nii.gz")
        if os.path.exists(path):
            return path, "nifti"

    # Priority 2: T1 dir (series subfolders with NIfTI)
    t1_acc = os.path.join(T1_FALLBACK, acc)
    if os.path.exists(t1_acc):
        for sub in os.listdir(t1_acc):
            sub_path = os.path.join(t1_acc, sub)
            if os.path.isdir(sub_path):
                nii_files = sorted([f for f in os.listdir(sub_path) if f.endswith(".nii.gz")])
                if nii_files:
                    best = max(nii_files, key=lambda f: os.path.getsize(os.path.join(sub_path, f)))
                    return os.path.join(sub_path, best), "nifti"

    # Priority 3: DICOM from argusdata3
    if acc in DICOM_MAP:
        dicom_path = DICOM_MAP[acc]
        if os.path.exists(dicom_path):
            return dicom_path, "dicom"

    return None, None


def extract_slices_nifti(nifti_path, num_slices=16):
    """
    Extract evenly-spaced axial slices from NIfTI.
    Same logic as convert_maximal_to_png.py for T2.
    """
    img = nib.load(nifti_path)
    data = img.get_fdata()

    # Handle 4D volumes (take first volume)
    if data.ndim == 4:
        data = data[:, :, :, 0]

    depth = data.shape[2]  # axial slices along Z
    if depth < 1:
        return None

    # 16 evenly-spaced indices
    indices = np.linspace(0, depth - 1, num_slices, dtype=int)

    slices = []
    for idx in indices:
        sl = data[:, :, idx]
        sl = np.rot90(sl)

        # 1-99 percentile normalization
        p1, p99 = np.percentile(sl, [1, 99])
        if p99 > p1:
            sl = np.clip(sl, p1, p99)
            sl = ((sl - p1) / (p99 - p1) * 255).astype(np.uint8)
        else:
            sl = np.zeros_like(sl, dtype=np.uint8)

        slices.append(sl)

    return slices


def extract_slices_dicom(dicom_path, num_slices=16):
    """
    Extract evenly-spaced axial slices from DICOM folder.
    Uses SimpleITK (same as mass_reprocess_mri.py).
    """
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(dicom_path)
    if not dicom_names:
        # Try specific series IDs
        series_ids = reader.GetGDCMSeriesIDs(dicom_path)
        for sid in series_ids:
            dicom_names = reader.GetGDCMSeriesFileNames(dicom_path, sid)
            if dicom_names:
                break
    if not dicom_names:
        return None

    reader.SetFileNames(dicom_names)
    image = reader.Execute()
    data = sitk.GetArrayFromImage(image)  # (Z, Y, X)

    if data.shape[0] < 3:
        return None

    depth = data.shape[0]
    indices = np.linspace(0, depth - 1, num_slices, dtype=int)

    slices = []
    for idx in indices:
        sl = data[idx, :, :]  # (Y, X) - DICOM is already axial
        sl = np.rot90(sl)

        p1, p99 = np.percentile(sl, [1, 99])
        if p99 > p1:
            sl = np.clip(sl, p1, p99)
            sl = ((sl - p1) / (p99 - p1) * 255).astype(np.uint8)
        else:
            sl = np.zeros_like(sl, dtype=np.uint8)

        slices.append(sl)

    return slices


def process_one(acc):
    """Process one accession: find T1 (NIfTI or DICOM), extract slices, save PNGs."""
    out_dir = os.path.join(OUTPUT_DIR, acc)

    # Skip if already done
    if os.path.exists(out_dir) and len([f for f in os.listdir(out_dir) if f.endswith(".png")]) >= NUM_SLICES:
        return "skip", acc

    path, source_type = find_t1_source(acc)
    if path is None:
        return "missing", acc

    try:
        if source_type == "nifti":
            slices = extract_slices_nifti(path, NUM_SLICES)
        elif source_type == "dicom":
            slices = extract_slices_dicom(path, NUM_SLICES)
        else:
            return "fail", f"{acc}: unknown source type {source_type}"

        if slices is None:
            return "fail", f"{acc}: no slices extracted"

        os.makedirs(out_dir, exist_ok=True)
        for i, sl in enumerate(slices):
            img = Image.fromarray(sl)
            img.save(os.path.join(out_dir, f"slice_{i:02d}.png"))

        return "ok", acc
    except Exception as e:
        return "fail", f"{acc}: {e}"


def main():
    # Load all accessions
    all_accs = set()
    for split in ["train", "val", "test"]:
        with open(os.path.join(JSONL_DIR, f"{split}.jsonl")) as f:
            for line in f:
                data = json.loads(line)
                for item in data["messages"][0]["content"]:
                    if item["type"] == "image":
                        path = item["image"].replace("file://", "")
                        all_accs.add(os.path.basename(os.path.dirname(path)))
                        break

    print(f"Total accessions: {len(all_accs)}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Process in parallel
    ok, skip, missing, fail = 0, 0, 0, 0
    missing_list = []

    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_one, acc): acc for acc in all_accs}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing T1"):
            status, info = future.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            elif status == "missing":
                missing += 1
                missing_list.append(info)
            else:
                fail += 1
                if fail <= 10:
                    print(f"  FAIL: {info}")

    print(f"\nResults:")
    print(f"  OK (converted): {ok}")
    print(f"  Skipped (cached): {skip}")
    print(f"  Missing (no T1 NIfTI): {missing}")
    print(f"  Failed: {fail}")
    print(f"  Total with T1 PNGs: {ok + skip} / {len(all_accs)} ({100*(ok+skip)/len(all_accs):.1f}%)")

    # Save missing list
    with open(os.path.join(OUTPUT_DIR, "missing_t1.json"), "w") as f:
        json.dump(missing_list, f, indent=2)
    print(f"Missing list saved to {os.path.join(OUTPUT_DIR, 'missing_t1.json')}")


if __name__ == "__main__":
    main()
