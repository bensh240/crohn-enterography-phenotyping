import os
from pathlib import Path
import SimpleITK as sitk
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# --- paths ---
# this folder holds both the original images and the masks
SEG_DIR = Path("/path/to/mre_nifti/AutoSegmentation")
CROPPED_NIFTI_DIR = Path("/path/to/code/Phase6_Binary_Classification/data/cropped_nifti")
CROPPED_NIFTI_DIR.mkdir(parents=True, exist_ok=True)

def _clamp_roi(index, size, img_size):
    index = [max(0, i) for i in index]
    end = [min(img_size[d]-1, index[d] + size[d] - 1) for d in range(3)]
    size = [end[d] - index[d] + 1 for d in range(3)]
    return tuple(index), tuple(size)

def _add_padding(index, size, padding, img_size):
    if padding <= 0:
        return index, size
    index = [index[d] - padding for d in range(3)]
    size  = [size[d]  + 2*padding for d in range(3)]
    return _clamp_roi(index, size, img_size)

def union_bbox(mask: sitk.Image, padding: int = 10):
    ls = sitk.LabelShapeStatisticsImageFilter()
    ls.Execute(mask)

    present = [l for l in ls.GetLabels() if l != 0]
    if not present:
        raise ValueError("No foreground labels found in mask.")

    mins = [1e18]*3; maxs = [-1e18]*3

    for L in present:
        i,j,k, sx,sy,sz = ls.GetBoundingBox(L)
        mins = [min(mins[d], [i,j,k][d]) for d in range(3)]
        maxs = [max(maxs[d], [i+sx-1, j+sy-1, k+sz-1][d]) for d in range(3)]

    index = tuple(int(mins[d]) for d in range(3))
    size  = tuple(int(maxs[d] - index[d] + 1) for d in range(3))

    index, size = _add_padding(index, size, padding, mask.GetSize())
    return index, size

def crop_to_bbox(img: sitk.Image, index, size) -> sitk.Image:
    return sitk.RegionOfInterest(img, size=list(size), index=list(index))

def process_single_patient(accession_number):
    try:
        patient_seg_dir = SEG_DIR / accession_number
        
        # 1. Load the original image (directly in the examination folder)
        orig_files = list(patient_seg_dir.glob("*.nii.gz"))
        if not orig_files:
            return (accession_number, "Original NIfTI not found in Ang's dir")
        orig_img_path = orig_files[0]
        
        # 2. Load the segmentation (in the seg subfolder)
        seg_files = list((patient_seg_dir / "seg").glob("*.nii.gz"))
        if not seg_files:
            return (accession_number, "Segmentation file not found")
        seg_path = seg_files[0]

        original_image = sitk.ReadImage(str(orig_img_path))
        mask = sitk.ReadImage(str(seg_path))

        try:
            idx, sz = union_bbox(mask, padding=10)
        except ValueError:
             return (accession_number, "Mask is empty (all zeros)")

        cropped_img = crop_to_bbox(original_image, idx, sz)
        output_path = CROPPED_NIFTI_DIR / f"{accession_number}.nii.gz"
        sitk.WriteImage(cropped_img, str(output_path))

        return (accession_number, "Success")
    except Exception as e:
        return (accession_number, f"Error: {str(e)}")

if __name__ == "__main__":
    # Take the accession numbers from the segmentation folder
    patient_ids = [p.name for p in SEG_DIR.iterdir() if p.is_dir()]
    print(f"🔍 Found {len(patient_ids)} patients in Ang's segmentation directory.")

    done_ids = {p.name.replace(".nii.gz", "") for p in CROPPED_NIFTI_DIR.glob("*.nii.gz")}
    patients_to_process = [pid for pid in patient_ids if pid not in done_ids]
    print(f"🚀 Processing {len(patients_to_process)} remaining patients...")

    if len(patients_to_process) == 0:
        print("Nothing to do.")
        exit()

    success_count = 0
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_single_patient, pid): pid for pid in patients_to_process}
        
        for future in tqdm(as_completed(futures), total=len(futures)):
            name, result = future.result()
            if result == "Success":
                success_count += 1
            else:
                print(f"⚠️ {name}: {result}")
    
    print(f"\n✅ Finished! Successfully cropped {success_count} / {len(patients_to_process)} patients.")