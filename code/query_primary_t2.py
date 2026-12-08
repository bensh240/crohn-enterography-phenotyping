#!/usr/bin/env python3
"""
Query the PRIMARY T2 series actually used per exam.
Each exam counted exactly once → numbers sum to 6,223.

Run on the cluster: python3 query_primary_t2.py
"""

import sqlite3
import json
import os
import csv

DB_PATH = "/path/to/registry_db/epirn_reports_v3a.db"
MULTILABEL_DIR = "/path/to/data/Phase6_Binary_Classification/multilabel_data_v3"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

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

def smart_group_t2(desc):
    d = desc.lower()
    if 'ssht2' in d or 'ssh' in d: return 'SSH-T2 (Philips)'
    if 'mvxd' in d: return 'T2 MVXD (Philips)'
    if 'drive' in d: return 'T2W DRIVE (Philips)'
    if 'haste' in d: return 'HASTE (Siemens)'
    if 'trufi' in d or 'truefisp' in d: return 'TrueFISP/TruFI (Siemens)'
    if 'fiesta' in d: return 'FIESTA (GE)'
    if 'ssfse' in d or 'ss-fse' in d or 'ss_fse' in d: return 'SSFSE (GE)'
    if 'balanced' in d or 'bffe' in d: return 'Balanced FFE (Philips)'
    if 'ssfp' in d: return 'SSFP'
    if 'single shot' in d or 'single_shot' in d: return 'Single-Shot FSE'
    if 't2w_spair' in d or 't2w spair' in d: return 'T2W SPAIR (Philips)'
    if 't2w_tse' in d or 't2w tse' in d: return 'T2W TSE (Philips)'
    if 't2' in d: return 'Other T2'
    return 'Other'

def t2_priority(desc):
    """Lower = higher priority. Mimics selection logic: prefer COR T2, then named T2."""
    d = desc.lower()
    # Priority: coronal T2 > named T2 protocols > axial > generic
    if 'cor' in d and ('ssht2' in d or 'ssh' in d): return 1
    if 'cor' in d and 'haste' in d: return 2
    if 'cor' in d and 't2' in d: return 3
    if 'ssht2' in d or 'ssh' in d: return 4
    if 'haste' in d: return 5
    if 'trufi' in d or 'truefisp' in d: return 6
    if 'drive' in d: return 7
    if 'mvxd' in d: return 8
    if 'fiesta' in d: return 9
    if 'ssfse' in d: return 10
    if 'balanced' in d or 'ssfp' in d: return 11
    if 't2' in d: return 12
    return 20

def main():
    # Load accessions
    accessions = set()
    for split in ['train_multilabel.csv', 'val_multilabel.csv', 'test_multilabel.csv']:
        path = os.path.join(MULTILABEL_DIR, split)
        with open(path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                accessions.add(row['accession_number'])

    print(f"Total accessions: {len(accessions)}")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    placeholders = ','.join(['?' for _ in accessions])
    cursor.execute(f"""
        SELECT d.accession_number, d.series_description, d.series_id
        FROM dicoms d
        WHERE d.accession_number IN ({placeholders})
          AND d.modality = 'MR'
        ORDER BY d.accession_number, d.series_id
    """, list(accessions))

    rows = cursor.fetchall()
    print(f"Total MR series: {len(rows)}")

    # Group series by accession
    acc_series = {}
    for acc, desc, sid in rows:
        if not desc:
            continue
        if is_t2_series(desc):
            if acc not in acc_series:
                acc_series[acc] = []
            acc_series[acc].append(desc)

    print(f"Accessions with T2 in DB: {len(acc_series)}")

    # For each accession, pick the primary T2
    primary_counts = {}
    primary_group_counts = {}
    no_t2_in_db = 0

    for acc in accessions:
        if acc in acc_series:
            # Pick highest priority T2
            candidates = acc_series[acc]
            best = min(candidates, key=t2_priority)
            group = smart_group_t2(best)
        else:
            # No T2 found in DB - these are cases where T2 came from NIfTI
            # without DB entry (likely from Singles/Singles2Final preprocessing)
            group = "Pre-processed NIfTI (no DB entry)"
            no_t2_in_db += 1

        primary_group_counts[group] = primary_group_counts.get(group, 0) + 1

    # Sort
    sorted_groups = sorted(primary_group_counts.items(), key=lambda x: -x[1])

    total = sum(v for _, v in sorted_groups)
    print(f"\n=== PRIMARY T2 per exam (total={total}, should be {len(accessions)}) ===")
    print(f"{'Group':<35} {'Count':>6} {'%':>7}")
    print("-" * 52)
    for group, count in sorted_groups:
        print(f"{group:<35} {count:>6} {100*count/total:>6.1f}%")

    print(f"\nNo T2 in DB (NIfTI only): {no_t2_in_db}")

    # Save
    stats = {
        "total": total,
        "primary_t2_groups": {g: c for g, c in sorted_groups},
    }

    json_path = os.path.join(OUTPUT_DIR, "primary_t2_stats.json")
    with open(json_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\nSaved to: {json_path}")

    # Generate barplot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        # Filter out tiny groups for readability
        plot_groups = [(g, c) for g, c in sorted_groups if c >= 20]

        fig, ax = plt.subplots(figsize=(11, 5))

        labels = [g for g, _ in plot_groups]
        counts = [c for _, c in plot_groups]

        colors = ['#015c68' if c > 500 else '#028090' for c in counts]

        bars = ax.barh(range(len(labels)), counts, color=colors, edgecolor='white', height=0.7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=11)
        ax.set_xlabel('Number of Exams (one per case)', fontsize=12)
        ax.set_title(f'Primary T2 Sequence Selected Per Exam (n={total:,})', fontsize=14, fontweight='bold', pad=15)
        ax.invert_yaxis()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        for bar, val in zip(bars, counts):
            ax.text(bar.get_width() + max(counts)*0.015, bar.get_y() + bar.get_height()/2,
                    f'{val:,}', va='center', fontsize=10, fontweight='bold')

        plt.tight_layout()
        png_path = os.path.join(OUTPUT_DIR, "primary_t2_barplot.png")
        plt.savefig(png_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"Saved barplot: {png_path}")
        plt.close()

    except ImportError:
        print("matplotlib not available")

    conn.close()

if __name__ == "__main__":
    main()
