import os
import json
import numpy as np
import nibabel as nib
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# --- CONFIG ---
MASTER_JSON = "/path/to/data/Phase6_Binary_Classification/data_cropped_v3/master_db_maximal.json"
OUTPUT_VLM_DIR = "/path/to/data/Phase6_Binary_Classification/vlm_data_maximal"
NUM_SLICES = 16

def extract_slices(nifti_path, num_slices=16):
    """Load a cropped NIfTI and extract 16 slices"""
    try:
        img = nib.load(nifti_path)
        data = img.get_fdata()
        
        # Intensity Normalization (0-255)
        p_low, p_high = np.percentile(data, (1, 99))
        data = np.clip(data, p_low, p_high)
        if p_high > p_low:
            data = (data - p_low) / (p_high - p_low) * 255.0
        data = data.astype(np.uint8)
        
        depth = data.shape[2]
        indices = np.linspace(0, depth - 1, num_slices, dtype=int)
        
        slices = []
        for idx in indices:
            # Rotate 90 degrees to align with standard viewing
            slice_data = np.rot90(data[:, :, idx])
            slices.append(Image.fromarray(slice_data).convert("L"))
        return slices
    except Exception as e:
        return None

def process_single_patient(item):
    acc, details = item
    try:
        split = details['split']
        patient_dir = os.path.join(OUTPUT_VLM_DIR, split, acc)
        os.makedirs(patient_dir, exist_ok=True)
        
        slices = extract_slices(details['inputs']['image_path'], NUM_SLICES)
        if slices is None:
            return None, f"Error processing {acc}"
            
        for i, img in enumerate(slices):
            img.save(os.path.join(patient_dir, f"slice_{i:02d}.png"))
            
        # Build the JSONL entry
        label_text = "Positive (LABEL=1)" if details['target']['is_sick'] == 1 else "Negative (LABEL=0)"
        
        content = []
        for i in range(NUM_SLICES):
            # full path for the JSONL
            img_full_path = os.path.join(patient_dir, f"slice_{i:02d}.png")
            content.append({"type": "image", "image": f"file://{img_full_path}"})
        
        content.append({"type": "text", "text": "Based on these 16 MRI slices, does the patient have active Crohn's disease?"})
        
        entry = {
            "messages": [
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": label_text}]}
            ]
        }
        return split, entry
    except Exception as e:
        return None, str(e)

if __name__ == "__main__":
    with open(MASTER_JSON, 'r') as f:
        master_db = json.load(f)
    
    print(f"📸 Starting extraction for {len(master_db)} patients...")
    
    jsonl_data = {'train': [], 'val': [], 'test': []}
    
    # 16 parallel workers
    with ProcessPoolExecutor(max_workers=16) as executor:
        items = list(master_db.items())
        for result in tqdm(executor.map(process_single_patient, items), total=len(items)):
            split, entry = result
            if split and entry:
                jsonl_data[split].append(entry)

    # Save the final JSONL files
    print("💾 Saving JSONL files...")
    for split in ['train', 'val', 'test']:
        output_file = os.path.join(OUTPUT_VLM_DIR, f"{split}.jsonl")
        with open(output_file, 'w') as f:
            for entry in jsonl_data[split]:
                f.write(json.dumps(entry) + "\n")
    
    print(f"✅ Finished! Dataset ready at: {OUTPUT_VLM_DIR}")