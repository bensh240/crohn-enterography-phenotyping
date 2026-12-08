#!/usr/bin/env python3
"""
Query T2 and T1 sequence names from the DB.
Run on the cluster: python3 query_sequence_names.py

Outputs:
  - sequence_stats.json (raw data)
  - sequence_barplot_t2.png (T2 barplot)
  - sequence_barplot_t1.png (T1 barplot)
"""

import sqlite3
import json
import os
import sys

DB_PATH = "/path/to/registry_db/epirn_reports_v3a.db"
MULTILABEL_DIR = "/path/to/data/Phase6_Binary_Classification/multilabel_data_v3"
T1_DIRS = [
    "/path/to/mre_nifti/Singles",
    "/path/to/mre_nifti/Singles2Final",
    "/path/to/mre_nifti/T1",
]
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# T2 patterns (from an earlier preprocessing script)
T2_PATTERNS = [
    "t2", "ssfse", "haste", "truefisp", "trufi", "fiesta",
    "balanced", "ssfp", "single shot", "single_shot", "ss-fse",
    "cor t2", "ax t2", "sag t2",
]

def is_t2_series(desc):
    if not desc:
        return False
    d = desc.lower()
    return any(p.lower() in d for p in T2_PATTERNS)

def main():
    import csv

    # Load our accession numbers
    train_path = os.path.join(MULTILABEL_DIR, "train_multilabel.csv")
    val_path = os.path.join(MULTILABEL_DIR, "val_multilabel.csv")
    test_path = os.path.join(MULTILABEL_DIR, "test_multilabel.csv")

    accessions = set()
    for path in [train_path, val_path, test_path]:
        with open(path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                accessions.add(row['accession_number'])

    print(f"Total accessions in our dataset: {len(accessions)}")

    # Connect to DB
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # ============================================================
    # PART 1: T2 sequence names
    # ============================================================
    print("\n=== T2 Sequence Analysis ===")

    placeholders = ','.join(['?' for _ in accessions])
    cursor.execute(f"""
        SELECT d.accession_number, d.series_description, d.series_id
        FROM dicoms d
        WHERE d.accession_number IN ({placeholders})
          AND d.modality = 'MR'
        ORDER BY d.accession_number, d.series_id
    """, list(accessions))

    rows = cursor.fetchall()
    print(f"Total MR series in DB for our accessions: {len(rows)}")

    # Count T2 series by description
    t2_by_desc = {}
    t2_accessions = {}  # track unique accessions per description
    all_series_by_desc = {}

    for acc, desc, sid in rows:
        if not desc:
            desc = "(empty)"

        # Count all series
        all_series_by_desc[desc] = all_series_by_desc.get(desc, 0) + 1

        # Check if T2
        if is_t2_series(desc):
            t2_by_desc[desc] = t2_by_desc.get(desc, 0) + 1
            if desc not in t2_accessions:
                t2_accessions[desc] = set()
            t2_accessions[desc].add(acc)

    # Sort by count
    t2_sorted = sorted(t2_by_desc.items(), key=lambda x: -x[1])

    print(f"\nT2 sequence names found ({len(t2_sorted)} unique):")
    print(f"{'SeriesDescription':<50} {'Series':>8} {'Patients':>10}")
    print("-" * 72)
    for desc, count in t2_sorted[:30]:
        n_patients = len(t2_accessions.get(desc, set()))
        print(f"{desc:<50} {count:>8} {n_patients:>10}")

    # ============================================================
    # PART 2: T1 analysis - check what T1 series exist in DB
    # ============================================================
    print("\n=== T1 Series Analysis ===")

    # T1 patterns (post-contrast typically has these names)
    T1_PATTERNS = ["t1", "lava", "vibe", "thrive", "3d gre", "post", "gad",
                   "contrast", "ce-", "dynamic", "portal"]

    def is_t1_series(desc):
        if not desc:
            return False
        d = desc.lower()
        return any(p.lower() in d for p in T1_PATTERNS)

    t1_by_desc = {}
    t1_accessions = {}

    for acc, desc, sid in rows:
        if not desc:
            continue
        if is_t1_series(desc):
            t1_by_desc[desc] = t1_by_desc.get(desc, 0) + 1
            if desc not in t1_accessions:
                t1_accessions[desc] = set()
            t1_accessions[desc].add(acc)

    t1_sorted = sorted(t1_by_desc.items(), key=lambda x: -x[1])

    print(f"\nT1/post-contrast sequence names found ({len(t1_sorted)} unique):")
    print(f"{'SeriesDescription':<50} {'Series':>8} {'Patients':>10}")
    print("-" * 72)
    for desc, count in t1_sorted[:30]:
        n_patients = len(t1_accessions.get(desc, set()))
        print(f"{desc:<50} {count:>8} {n_patients:>10}")

    # ============================================================
    # PART 3: T1 file availability
    # ============================================================
    print("\n=== T1 File Availability ===")

    t1_found = 0
    t1_missing = 0
    t1_source_counts = {"Singles": 0, "Singles2Final": 0, "T1_dir": 0, "missing": 0}

    for acc in accessions:
        found = False
        for src_dir in T1_DIRS[:2]:  # Singles, Singles2Final
            if os.path.exists(os.path.join(src_dir, acc, "t1_img.nii.gz")):
                t1_found += 1
                t1_source_counts[os.path.basename(src_dir)] += 1
                found = True
                break
        if not found:
            t1_dir = os.path.join(T1_DIRS[2], acc)
            if os.path.exists(t1_dir) and any(f.endswith('.nii.gz') for d in os.listdir(t1_dir) if os.path.isdir(os.path.join(t1_dir, d)) for f in os.listdir(os.path.join(t1_dir, d))):
                t1_found += 1
                t1_source_counts["T1_dir"] += 1
                found = True
        if not found:
            t1_missing += 1
            t1_source_counts["missing"] += 1

    print(f"T1 found: {t1_found}/{len(accessions)} ({100*t1_found/len(accessions):.1f}%)")
    print(f"T1 missing: {t1_missing}/{len(accessions)} ({100*t1_missing/len(accessions):.1f}%)")
    print(f"Sources: {t1_source_counts}")

    # ============================================================
    # PART 4: Save data for plotting
    # ============================================================

    # Normalize T2 descriptions to groups for cleaner barplot
    def normalize_t2(desc):
        d = desc.lower()
        if 'haste' in d: return 'HASTE'
        if 'ssfse' in d: return 'SSFSE'
        if 'truefisp' in d or 'trufi' in d: return 'TrueFISP/TruFI'
        if 'fiesta' in d: return 'FIESTA'
        if 'balanced' in d or 'bffe' in d: return 'Balanced SSFP'
        if 'ssfp' in d: return 'SSFP'
        if 'single shot' in d or 'single_shot' in d or 'ss-fse' in d or 'ss_fse' in d: return 'Single-Shot FSE'
        if 't2' in d: return 'T2 (generic)'
        return desc[:30]

    # Group T2
    t2_groups = {}
    t2_group_accs = {}
    for desc, count in t2_sorted:
        group = normalize_t2(desc)
        t2_groups[group] = t2_groups.get(group, 0) + count
        if group not in t2_group_accs:
            t2_group_accs[group] = set()
        t2_group_accs[group].update(t2_accessions.get(desc, set()))

    t2_groups_sorted = sorted(t2_groups.items(), key=lambda x: -x[1])

    print("\n=== T2 Grouped ===")
    print(f"{'Group':<25} {'Series':>8} {'Patients':>10}")
    print("-" * 47)
    for group, count in t2_groups_sorted:
        n = len(t2_group_accs.get(group, set()))
        print(f"{group:<25} {count:>8} {n:>10}")

    # Save to JSON
    stats = {
        "total_accessions": len(accessions),
        "t2_raw": {desc: {"series": count, "patients": len(t2_accessions.get(desc, set()))}
                   for desc, count in t2_sorted},
        "t2_grouped": {group: {"series": count, "patients": len(t2_group_accs.get(group, set()))}
                       for group, count in t2_groups_sorted},
        "t1_raw": {desc: {"series": count, "patients": len(t1_accessions.get(desc, set()))}
                   for desc, count in t1_sorted},
        "t1_availability": {
            "found": t1_found,
            "missing": t1_missing,
            "sources": t1_source_counts,
        },
    }

    json_path = os.path.join(OUTPUT_DIR, "sequence_stats.json")
    with open(json_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\nSaved stats to: {json_path}")

    # ============================================================
    # PART 5: Generate barplots
    # ============================================================
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np

        # T2 barplot (grouped, by patients)
        fig, ax = plt.subplots(figsize=(12, 6))
        groups = [g for g, _ in t2_groups_sorted if t2_groups[g] >= 5]
        patients = [len(t2_group_accs[g]) for g in groups]

        bars = ax.barh(range(len(groups)), patients, color='#028090', edgecolor='white')
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels(groups, fontsize=12)
        ax.set_xlabel('Number of Patients', fontsize=13)
        ax.set_title('T2-Weighted Sequence Names in Our Dataset (6,223 exams)', fontsize=14, fontweight='bold')
        ax.invert_yaxis()

        # Add value labels
        for bar, val in zip(bars, patients):
            ax.text(bar.get_width() + max(patients)*0.01, bar.get_y() + bar.get_height()/2,
                    f'{val:,}', va='center', fontsize=11)

        plt.tight_layout()
        t2_path = os.path.join(OUTPUT_DIR, "sequence_barplot_t2.png")
        plt.savefig(t2_path, dpi=150, bbox_inches='tight')
        print(f"Saved T2 barplot: {t2_path}")
        plt.close()

        # T1 barplot (by patients, top 15)
        if t1_sorted:
            fig, ax = plt.subplots(figsize=(12, 6))
            t1_top = t1_sorted[:15]
            descs = [d[:40] for d, _ in t1_top]
            patients_t1 = [len(t1_accessions[d]) for d, _ in t1_top]

            bars = ax.barh(range(len(descs)), patients_t1, color='#00A896', edgecolor='white')
            ax.set_yticks(range(len(descs)))
            ax.set_yticklabels(descs, fontsize=10)
            ax.set_xlabel('Number of Patients', fontsize=13)
            ax.set_title('T1 Post-Contrast Sequence Names in Our Dataset', fontsize=14, fontweight='bold')
            ax.invert_yaxis()

            for bar, val in zip(bars, patients_t1):
                ax.text(bar.get_width() + max(patients_t1)*0.01, bar.get_y() + bar.get_height()/2,
                        f'{val:,}', va='center', fontsize=11)

            plt.tight_layout()
            t1_path = os.path.join(OUTPUT_DIR, "sequence_barplot_t1.png")
            plt.savefig(t1_path, dpi=150, bbox_inches='tight')
            print(f"Saved T1 barplot: {t1_path}")
            plt.close()

    except ImportError:
        print("\nmatplotlib not available - skipping plots. Use the JSON to plot locally.")

    conn.close()
    print("\nDone!")

if __name__ == "__main__":
    main()
