import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

INPUT_CSV = "data/master_cohort_v16.csv"
# Output folder for the splits
OUTPUT_DIR = "/path/to/data/Phase4_Dataset_Splits/V16_Cohort"

def intelligent_split():
    print(f"🔄 Loading Master Cohort from {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    
    # 1. Patients without an ID: use the accession number as their ID so they are not grouped together by mistake
    df['patient_id'] = df['patient_id'].fillna(df['accession_number'])
    
    # 2. Patient-level aggregation
    print("🧠 Aggregating data at the Patient level...")
    patient_df = df.groupby('patient_id').agg(
        has_surgery=('event_surgury', 'max'), # surgery after any of the patient's scans
        has_disease=('has_disease', 'max'),   # disease on any of the patient's scans
        scan_count=('accession_number', 'count')
    ).reset_index()

    # 3. Stratification label, to keep the splits balanced
    # 0 = no disease | 1 = disease without surgery | 2 = disease with surgery
    def get_strat_label(row):
        if row['has_surgery'] == 1: return 2
        elif row['has_disease'] == True: return 1
        else: return 0
    
    patient_df['strat_label'] = patient_df.apply(get_strat_label, axis=1)

    print(f"👥 Total unique patients: {len(patient_df)}")
    
    # 4. First split: 80% (train + val) versus 20% (test)
    train_val_patients, test_patients = train_test_split(
        patient_df, 
        test_size=0.20, 
        stratify=patient_df['strat_label'], 
        random_state=42 # fixed seed, so the split is reproducible
    )
    
    # Second split inside the 80%: 70% train and 10% validation (one eighth of the 80%)
    train_patients, val_patients = train_test_split(
        train_val_patients, 
        test_size=0.125, # 0.125 * 80% = 10%
        stratify=train_val_patients['strat_label'], 
        random_state=42
    )

    # 5. Map the patient-level split back to the scans
    train_scans = df[df['patient_id'].isin(train_patients['patient_id'])]
    val_scans = df[df['patient_id'].isin(val_patients['patient_id'])]
    test_scans = df[df['patient_id'].isin(test_patients['patient_id'])]

    # 6. Save the outputs
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    train_scans.to_csv(os.path.join(OUTPUT_DIR, "train_v16.csv"), index=False)
    val_scans.to_csv(os.path.join(OUTPUT_DIR, "val_v16.csv"), index=False)
    test_scans.to_csv(os.path.join(OUTPUT_DIR, "test_v16.csv"), index=False)

    # 7. Print a summary report
    print("\n==================================================")
    print("✅ DATASET SPLIT COMPLETE (Patient-Level Leakage Free!)")
    print("==================================================")
    print(f"📁 Output Directory: {OUTPUT_DIR}\n")
    
    for name, split_df in [("TRAIN (70%)", train_scans), ("VAL (10%)", val_scans), ("TEST (20%)", test_scans)]:
        sick_pct = (split_df['has_disease'].sum() / len(split_df)) * 100
        surg_count = split_df['event_surgury'].sum()
        print(f"🔹 {name:<12} | {len(split_df):<4} scans | Sick: {sick_pct:.1f}% | Surgeries: {int(surg_count)}")
    print("==================================================")

if __name__ == "__main__":
    intelligent_split()