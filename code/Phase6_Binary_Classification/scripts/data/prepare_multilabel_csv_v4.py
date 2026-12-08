"""
prepare_multilabel_csv_v4.py - Extend v2 CSVs with extended clinical features for V16
=====================================================================================
Adds clinical features to existing multilabel_data_v2 CSVs.

Feature sources and definitions (confirmed with the data team):
  From DB (reports table):
    - Time_to_index: years from diagnosis to MRI (negative = MRI after diagnosis)
    - age_at_diagnosis: age at Crohn's diagnosis
    - sex: M=1, F=0

  From the linked clinical DICOM_files_hash.csv:
    - CCI_at_diagnosis: Charlson Comorbidity Index at diagnosis (0-16)
    - disease_activity: clustering model output at diagnosis (1-5, ordinal).
                        NULL = not sick at diagnosis time.
    - SES_points: Socioeconomic status (NOT SES-CD!). 0-17, stable over time.
    - diagnostic_delay: years from symptoms to diagnosis (0-5)

  Derived binary history features (from time_to columns):
    All time_to columns are relative to DICOM/MRI date.
    Negative = event happened BEFORE the scan.
    NULL = event never happened.

    Outcomes in the linked clinical CSV:
      time_to_1.0 = first surgery EVER (relative to MRI date)
      time_to_1.1 = first surgery AFTER MRI date (always >= 0)
      time_to_2.0 = first steroid dependence EVER
      time_to_2.1 = first steroid dependence AFTER MRI date
      time_to_3.0 = first biologic switch EVER
      time_to_3.1 = first biologic switch AFTER MRI date
      Time_to_first_EIM_indication = first extra-intestinal manifestation
      Time_to_first_perianal_indication = first perianal disease

    We derive BINARY features for events BEFORE the scan (safe as model input):
      had_surgery_before: 1 if time_to_1.0 < 0
      had_steroid_dep_before: 1 if time_to_2.0 < 0
      had_biologic_switch_before: 1 if time_to_3.0 < 0
      had_EIM_before: 1 if Time_to_first_EIM_indication < 0
      had_perianal_before: 1 if Time_to_first_perianal_indication < 0

  Mask:
    - has_clinical: 1 if accession found in the linked clinical CSV, 0 otherwise

Data sources (priority order):
  1. the linked clinical DICOM_files_hash.csv -- has ALL features for ~4,052 scans
  2. DB fallback (reports table) -- has Time_to_index, age_at_diagnosis, sex only

Missing data handling:
  - Imputation values computed from TRAIN split only (no leakage)
  - Median for continuous features, mode for sex
  - 0 for binary history features (conservative: assume event didn't happen)
  - disease_activity NULL: imputed as 0 (= not sick at diagnosis)
  - has_clinical=1 ONLY if accession was found in the linked clinical CSV

Output: multilabel_data_v4/{train,val,test}_multilabel.csv + imputation_stats.json

Usage:
  python -u prepare_multilabel_csv_v4.py
  python -u prepare_multilabel_csv_v4.py --linked-csv /path/to/DICOM_files_hash.csv
"""

import os
import json
import sqlite3
import csv
import argparse
from collections import Counter

# === PATHS ===
DB_PATH = "/path/to/registry_db/epirn_reports_v3a.db"
INPUT_DIR = "/path/to/data/Phase6_Binary_Classification/multilabel_data_v2"
OUTPUT_DIR = "/path/to/data/Phase6_Binary_Classification/multilabel_data_v4"
LINKED_CSV = "/path/to/data/Phase6_Binary_Classification/data/DICOM_files_hash.csv"

# === FEATURE DEFINITIONS ===

# Continuous features (will be StandardScaled at train time)
CONTINUOUS_COLS = ["Time_to_index", "age_at_diagnosis", "CCI_at_diagnosis",
                   "disease_activity_5", "SES_points", "diagnostic_delay"]

# Binary features (not scaled)
HISTORY_BINARY_COLS = ["had_surgery_before", "had_steroid_dep_before",
                       "had_biologic_switch_before", "had_EIM_before",
                       "had_perianal_before"]
OTHER_BINARY_COLS = ["sex", "has_clinical"]
BINARY_COLS = HISTORY_BINARY_COLS + OTHER_BINARY_COLS

# All output columns (order matters for CSV)
NEW_CSV_COLS = CONTINUOUS_COLS + HISTORY_BINARY_COLS + OTHER_BINARY_COLS

# linked clinical CSV source columns for continuous features
LINKED_CONTINUOUS = ["Time_to_index", "age_at_diagnosis", "sex",
                        "CCI_at_diagnosis", "disease_activity_5", "SES_points",
                        "diagnostic_delay"]

# linked clinical CSV source columns for deriving binary history features
LINKED_TIME_COLS = {
    "had_surgery_before": "time_to_1.0",        # First surgery ever (neg = before MRI)
    "had_steroid_dep_before": "time_to_2.0",     # First steroid dependence ever
    "had_biologic_switch_before": "time_to_3.0", # First biologic switch ever
    "had_EIM_before": "Time_to_first_EIM_indication",
    "had_perianal_before": "Time_to_first_perianal_indication",
}

# DB columns (fallback for accessions not in the linked clinical CSV)
DB_CLINICAL_COLS = ["Time_to_index", "age_at_diagnosis", "sex"]


def load_linked_csv(csv_path):
    """Load the linked clinical CSV and return dict keyed by accession_number."""
    clinical_dict = {}
    if not os.path.exists(csv_path):
        print(f"  WARNING: linked clinical CSV not found at {csv_path}")
        return clinical_dict

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        available_cols = reader.fieldnames
        print(f"  linked clinical CSV columns ({len(available_cols)}): {available_cols[:10]}...")

        for row in reader:
            acc = row.get("accession_number")
            if acc is None:
                continue

            entry = {}
            # Continuous features
            for col in LINKED_CONTINUOUS:
                val = row.get(col)
                if val is not None and val.strip() not in ("", "NA", "na", "NaN", "nan"):
                    entry[col] = val.strip()
                else:
                    entry[col] = None

            # Binary history features derived from time_to columns
            for binary_col, src_col in LINKED_TIME_COLS.items():
                val = row.get(src_col)
                if val is not None and val.strip() not in ("", "NA", "na", "NaN", "nan"):
                    try:
                        t = float(val.strip())
                        entry[binary_col] = 1 if t < 0 else 0  # Negative = happened before scan
                    except (ValueError, TypeError):
                        entry[binary_col] = None
                else:
                    # NULL = event never happened
                    entry[binary_col] = 0

            clinical_dict[acc] = entry

    print(f"  Loaded {len(clinical_dict)} accessions from linked clinical CSV")
    return clinical_dict


def fetch_db_clinical(accessions):
    """Fetch basic clinical features from reports table (fallback)."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cols = ", ".join(DB_CLINICAL_COLS)
    placeholders = ", ".join(["?"] * len(accessions))
    query = f"""
        SELECT accession_number, {cols}
        FROM reports
        WHERE accession_number IN ({placeholders})
    """
    cursor.execute(query, list(accessions))
    rows = cursor.fetchall()
    conn.close()

    db_dict = {}
    for row in rows:
        acc = row[0]
        if acc not in db_dict:
            db_dict[acc] = {
                "Time_to_index": row[1],
                "age_at_diagnosis": row[2],
                "sex": row[3],
            }
        else:
            existing = db_dict[acc]
            if existing["Time_to_index"] is None and row[1] is not None:
                existing["Time_to_index"] = row[1]
            if existing["age_at_diagnosis"] is None and row[2] is not None:
                existing["age_at_diagnosis"] = row[2]
            if existing["sex"] is None and row[3] is not None:
                existing["sex"] = row[3]

    return db_dict


def merge_clinical_sources(all_accessions, linked_dict, db_dict):
    """Merge linked clinical CSV and DB data, prioritizing the linked clinical CSV."""
    merged = {}
    linked_accessions = set()

    for acc in all_accessions:
        entry = {}

        if acc in linked_dict:
            linked_accessions.add(acc)
            ang = linked_dict[acc]

            # Copy all fields from the linked clinical CSV
            for col in LINKED_CONTINUOUS:
                entry[col] = ang.get(col)
            for col in HISTORY_BINARY_COLS:
                entry[col] = ang.get(col)

        elif acc in db_dict:
            # Fallback: DB has only Time_to_index, age, sex
            db = db_dict[acc]
            entry["Time_to_index"] = db.get("Time_to_index")
            entry["age_at_diagnosis"] = db.get("age_at_diagnosis")
            entry["sex"] = db.get("sex")
            # CSV-only columns: will be imputed
            entry["CCI_at_diagnosis"] = None
            entry["disease_activity_5"] = None
            entry["SES_points"] = None
            entry["diagnostic_delay"] = None
            # History: conservative default (0 = didn't happen)
            for col in HISTORY_BINARY_COLS:
                entry[col] = 0
        else:
            # No data at all
            for col in LINKED_CONTINUOUS:
                entry[col] = None
            for col in HISTORY_BINARY_COLS:
                entry[col] = 0

        merged[acc] = entry

    return merged, linked_accessions


def compute_imputation_values(samples, clinical_dict, linked_accessions):
    """Compute imputation values from training data only (no leakage)."""
    feature_values = {col: [] for col in CONTINUOUS_COLS}
    sex_values = []
    history_rates = {col: [] for col in HISTORY_BINARY_COLS}

    for s in samples:
        acc = s["accession_number"]
        if acc not in clinical_dict:
            continue
        clin = clinical_dict[acc]

        for col in CONTINUOUS_COLS:
            val = clin.get(col)
            if val is not None:
                try:
                    feature_values[col].append(float(val))
                except (ValueError, TypeError):
                    pass

        sex_val = clin.get("sex")
        if sex_val is not None and sex_val in ("M", "F"):
            sex_values.append(sex_val)

        # History binary features
        if acc in linked_accessions:
            for col in HISTORY_BINARY_COLS:
                val = clin.get(col)
                if val is not None:
                    history_rates[col].append(int(val))

    # Medians for continuous features
    imputation = {}
    for col in CONTINUOUS_COLS:
        vals = sorted(feature_values[col])
        if vals:
            imputation[f"median_{col}"] = vals[len(vals) // 2]
        else:
            imputation[f"median_{col}"] = 0.0
        imputation[f"n_train_with_{col}"] = len(vals)

    # Special: disease_activity_5 NULL = not sick at diagnosis -> impute as 0
    imputation["median_disease_activity_5"] = 0.0
    imputation["note_disease_activity_5"] = "NULL means not sick at diagnosis, imputed as 0"

    # Mode for sex
    sex_counts = Counter(sex_values)
    imputation["mode_sex"] = sex_counts.most_common(1)[0][0] if sex_counts else "M"
    imputation["n_train_with_sex"] = len(sex_values)

    # History binary: 0 = conservative default (event didn't happen)
    for col in HISTORY_BINARY_COLS:
        vals = history_rates[col]
        rate = sum(vals) / len(vals) if vals else 0.0
        imputation[f"rate_{col}"] = rate
        imputation[f"impute_{col}"] = 0  # Conservative: assume didn't happen
        imputation[f"n_train_with_{col}"] = len(vals)

    imputation["n_train_total"] = len(samples)
    imputation["n_train_in_linked"] = sum(
        1 for s in samples if s["accession_number"] in linked_accessions
    )

    return imputation


def load_v2_csv(csv_path):
    """Load existing v2 CSV and return list of row dicts."""
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows


def encode_sex(sex_str):
    """Encode sex as numeric: M=1, F=0."""
    if sex_str == "M":
        return 1
    elif sex_str == "F":
        return 0
    return None


def safe_float(val):
    """Convert value to float, return None on failure."""
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def write_v4_csv(rows, clinical_dict, linked_accessions, imputation_values, output_path):
    """Write v4 CSV with all clinical features added."""
    original_cols = list(rows[0].keys())
    header = original_cols + NEW_CSV_COLS

    written = 0
    n_linked = 0
    n_db_only = 0
    n_no_data = 0

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for row in rows:
            acc = row["accession_number"]
            clin = clinical_dict.get(acc, {})

            has_clinical = 1 if acc in linked_accessions else 0

            if acc in linked_accessions:
                n_linked += 1
            elif acc in clinical_dict and any(v is not None for v in clin.values()):
                n_db_only += 1
            else:
                n_no_data += 1

            # Process continuous features
            feature_vals = {}
            for col in CONTINUOUS_COLS:
                val = safe_float(clin.get(col))
                if val is None:
                    val = imputation_values[f"median_{col}"]
                feature_vals[col] = val

            # Process sex
            sex_encoded = encode_sex(clin.get("sex"))
            if sex_encoded is None:
                sex_encoded = 1 if imputation_values["mode_sex"] == "M" else 0

            # Process history binary features
            history_vals = {}
            for col in HISTORY_BINARY_COLS:
                val = clin.get(col)
                if val is not None:
                    history_vals[col] = int(val)
                else:
                    history_vals[col] = imputation_values[f"impute_{col}"]

            # Build output row
            original_values = [row[col] for col in original_cols]
            clinical_values = (
                [f"{feature_vals[col]:.4f}" for col in CONTINUOUS_COLS]
                + [history_vals[col] for col in HISTORY_BINARY_COLS]
                + [sex_encoded, has_clinical]
            )
            writer.writerow(original_values + clinical_values)
            written += 1

    return written, n_linked, n_db_only, n_no_data


def print_clinical_stats(csv_path, split_name):
    """Print clinical feature statistics for a split."""
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    n = len(rows)
    print(f"\n  Clinical stats for {split_name} ({n} samples):")
    print(f"  {'-'*65}")

    # has_clinical distribution
    n_real = sum(1 for r in rows if int(r["has_clinical"]) == 1)
    n_imputed = n - n_real
    print(f"  has_clinical=1 (linked CSV):  {n_real:>5} ({100*n_real/n:.1f}%)")
    print(f"  has_clinical=0 (DB/imputed): {n_imputed:>5} ({100*n_imputed/n:.1f}%)")

    # Continuous features
    for col in CONTINUOUS_COLS:
        values = [float(r[col]) for r in rows]
        real_values = [float(r[col]) for r in rows if int(r["has_clinical"]) == 1]
        print(f"\n  {col}:")
        print(f"    All:  min={min(values):.2f}, max={max(values):.2f}, "
              f"mean={sum(values)/len(values):.2f}")
        if real_values:
            print(f"    Real: min={min(real_values):.2f}, max={max(real_values):.2f}, "
                  f"mean={sum(real_values)/len(real_values):.2f}")

    # History binary features
    print(f"\n  History (events before scan):")
    for col in HISTORY_BINARY_COLS:
        n_pos = sum(1 for r in rows if int(r[col]) == 1)
        n_pos_real = sum(1 for r in rows if int(r[col]) == 1 and int(r["has_clinical"]) == 1)
        print(f"    {col:<30} {n_pos:>4}/{n} ({100*n_pos/n:.1f}%)  "
              f"[real: {n_pos_real}]")

    # Sex distribution
    sex_1 = sum(1 for r in rows if int(r["sex"]) == 1)
    sex_0 = n - sex_1
    print(f"\n  sex: M(1)={sex_1} ({100*sex_1/n:.1f}%), F(0)={sex_0} ({100*sex_0/n:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Prepare v4 multilabel CSVs with extended clinical features")
    parser.add_argument("--linked-csv", default=LINKED_CSV,
                        help=f"Path to the linked clinical CSV (default: {LINKED_CSV})")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("prepare_multilabel_csv_v4.py - Extended Clinical Features for V16")
    print("=" * 70)
    print(f"\nFeature summary:")
    print(f"  Continuous ({len(CONTINUOUS_COLS)}): {CONTINUOUS_COLS}")
    print(f"  History binary ({len(HISTORY_BINARY_COLS)}): {HISTORY_BINARY_COLS}")
    print(f"  Other binary ({len(OTHER_BINARY_COLS)}): {OTHER_BINARY_COLS}")
    print(f"  Total new columns: {len(NEW_CSV_COLS)}")
    print()

    # === Step 1: Load all v2 CSVs ===
    splits = {}
    all_accessions = set()
    for split_name in ["train", "val", "test"]:
        csv_path = os.path.join(INPUT_DIR, f"{split_name}_multilabel.csv")
        print(f"Loading v2 {split_name} from {csv_path}...")
        rows = load_v2_csv(csv_path)
        splits[split_name] = rows
        accs = {r["accession_number"] for r in rows}
        all_accessions.update(accs)
        print(f"  -> {len(rows)} samples")

    print(f"\nTotal samples: {sum(len(v) for v in splits.values())}")
    print(f"Unique accessions: {len(all_accessions)}")

    # === Step 2: Load the linked clinical CSV ===
    print(f"\nLoading the linked clinical CSV: {args.linked_csv}")
    linked_dict = load_linked_csv(args.linked_csv)

    linked_accs = set(linked_dict.keys())
    overlap = all_accessions & linked_accs
    print(f"  Overlap with our dataset: {len(overlap)}/{len(all_accessions)} "
          f"({100*len(overlap)/len(all_accessions):.1f}%)")

    # === Step 3: Fetch DB fallback for remaining accessions ===
    remaining_accs = all_accessions - linked_accs
    print(f"\nFetching DB fallback for {len(remaining_accs)} remaining accessions...")
    db_dict = fetch_db_clinical(remaining_accs)
    print(f"  -> Got DB data for {len(db_dict)} accessions")

    # === Step 4: Merge sources ===
    print(f"\nMerging clinical data sources...")
    clinical_dict, linked_accessions = merge_clinical_sources(
        all_accessions, linked_dict, db_dict
    )

    # Coverage stats
    print(f"\n  Feature coverage:")
    for col in LINKED_CONTINUOUS:
        n_with = sum(1 for acc in all_accessions
                     if acc in clinical_dict and clinical_dict[acc].get(col) is not None)
        print(f"    {col:<30} {n_with}/{len(all_accessions)} ({100*n_with/len(all_accessions):.1f}%)")

    for col in HISTORY_BINARY_COLS:
        n_pos = sum(1 for acc in all_accessions
                    if acc in clinical_dict and clinical_dict[acc].get(col) == 1)
        n_has = sum(1 for acc in all_accessions
                    if acc in linked_accessions)
        print(f"    {col:<30} {n_pos}/{n_has} positive (of linked-CSV rows)")

    # === Step 5: Compute imputation values from TRAIN ONLY ===
    print(f"\nComputing imputation values from train split...")
    train_samples = [{"accession_number": r["accession_number"]} for r in splits["train"]]
    imputation_values = compute_imputation_values(
        train_samples, clinical_dict, linked_accessions
    )

    print(f"\n  Imputation values (from train only):")
    for col in CONTINUOUS_COLS:
        median_key = f"median_{col}"
        n_key = f"n_train_with_{col}"
        print(f"    {col:<25} median={imputation_values[median_key]:.4f}  "
              f"coverage={imputation_values[n_key]}/{imputation_values['n_train_total']}")
    print(f"    {'sex':<25} mode={imputation_values['mode_sex']}  "
          f"coverage={imputation_values['n_train_with_sex']}/{imputation_values['n_train_total']}")
    for col in HISTORY_BINARY_COLS:
        rate_key = f"rate_{col}"
        n_key = f"n_train_with_{col}"
        print(f"    {col:<25} rate={imputation_values[rate_key]:.3f}  "
              f"n={imputation_values[n_key]}  impute=0")
    print(f"  Train in linked clinical CSV:  {imputation_values['n_train_in_linked']}/{imputation_values['n_train_total']}")

    # Save imputation stats
    stats_path = os.path.join(OUTPUT_DIR, "imputation_stats.json")
    with open(stats_path, "w") as f:
        json.dump(imputation_values, f, indent=2)
    print(f"  Saved imputation stats to {stats_path}")

    # === Step 6: Write v4 CSVs ===
    for split_name, rows in splits.items():
        output_path = os.path.join(OUTPUT_DIR, f"{split_name}_multilabel.csv")
        written, n_ang, n_db, n_none = write_v4_csv(
            rows, clinical_dict, linked_accessions, imputation_values, output_path
        )
        print(f"\n{split_name}: wrote {written} rows to {output_path}")
        print(f"  linked clinical CSV: {n_ang}, DB-only: {n_db}, No data: {n_none}")

        print_clinical_stats(output_path, split_name)

    print(f"\n{'='*70}")
    print(f"Done! Files saved to: {OUTPUT_DIR}")
    print(f"  Continuous (StandardScaled at train time): {CONTINUOUS_COLS}")
    print(f"  History binary (not scaled): {HISTORY_BINARY_COLS}")
    print(f"  Other binary (not scaled): {OTHER_BINARY_COLS}")
    print(f"  Total columns added: {len(NEW_CSV_COLS)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
