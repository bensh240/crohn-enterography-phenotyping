#!/usr/bin/env python3
"""
Query the PRIMARY T1 post-contrast series actually used per exam.
Each exam counted exactly once → numbers sum to 6,223.

T1 source priority (from process_t1_to_png.py):
  1. Singles/{acc}/t1_img.nii.gz
  2. Singles2Final/{acc}/t1_img.nii.gz
  3. T1/{acc}/{series_uid}/*.nii.gz (largest file)
  4. No T1 available (905 exams)

Since we don't know which DICOM series the NIfTI came from,
we pick the most likely T1 post-contrast series from the DB
for each exam (by priority), matching what the pipeline would select.

Run on the cluster: python3 query_primary_t1.py
"""

import sqlite3
import json
import os
import csv

DB_PATH = "/path/to/registry_db/epirn_reports_v3a.db"
MULTILABEL_DIR = "/path/to/data/Phase6_Binary_Classification/multilabel_data_v3"
T1_IMAGES_DIR = "/path/to/data/Phase6_Binary_Classification/t1_images"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# T1 post-contrast patterns (case-insensitive substring match)
T1_PATTERNS = [
    "mdixon", "m-dixon", "m_dixon",
    "vibe", "t1_vibe", "t1 vibe",
    "thrive", "encase",
    "dynamic", "contrast",
    "gad", "+gad", "*gad",
    "t1w", "t1_", "t1 ",
    "dixon",
    "lava",  # GE equivalent
    "post",  # post-contrast
]

# Exclude patterns (localizers, pre-contrast, non-imaging)
T1_EXCLUDE = [
    "localizer", "loc", "scout", "survey",
    "pre_contrast", "pre-contrast", "precontrast",
    "t2", "dwi", "diff", "adc", "b0", "b50", "b800",
    "stir", "flair",
]


def is_t1_series(desc):
    """Check if a series description looks like T1 post-contrast."""
    if not desc:
        return False
    d = desc.lower()
    # Exclude non-T1
    for excl in T1_EXCLUDE:
        if excl in d:
            return False
    # Match T1 patterns
    return any(p in d for p in T1_PATTERNS)


def smart_group_t1(desc):
    """Group T1 series into families."""
    d = desc.lower()
    if 'emdixon' in d:
        return 'emDIXON (Philips enhanced)'
    if 'mdixon' in d or 'm-dixon' in d or 'm_dixon' in d:
        if 'gad' in d or '+' in d:
            return 'mDIXON +GAD (Philips)'
        return 'mDIXON (Philips)'
    if 'dixon' in d:
        if 'vibe' in d:
            return 'VIBE DIXON (Siemens)'
        return 'Dixon (generic)'
    if 'encase' in d or 'thrive' in d:
        return 'THRIVE/eTHRIVE (Philips)'
    if 'vibe' in d:
        if 'cor' in d:
            return 'VIBE coronal (Siemens)'
        if 'tra' in d or 'ax' in d:
            return 'VIBE axial (Siemens)'
        return 'VIBE (Siemens)'
    if 'lava' in d:
        return 'LAVA (GE)'
    if 'dynamic' in d and 'contrast' in d:
        return 'Dynamic Contrast'
    if 'gad' in d or 'contrast' in d or 'post' in d:
        return 'T1 post-contrast (other)'
    if 't1' in d:
        return 'T1 (generic)'
    return 'Other'


def t1_priority(desc):
    """Lower = higher priority. Prefer the series most likely used by the pipeline."""
    d = desc.lower()
    # mDIXON W+IP +GAD is the most common (3,667 in raw counts)
    if 'mdixon' in d and ('w+ip' in d or 'w +ip' in d) and 'gad' in d:
        return 1
    if 'mdixon' in d and 'gad' in d:
        return 2
    if 'emdixon' in d:
        return 3
    # THRIVE/eTHRIVE (Philips volumetric)
    if 'encase' in d and 'thrive' in d:
        return 4
    if 'thrive' in d:
        return 5
    # mDIXON without explicit GAD
    if 'mdixon' in d or 'm-dixon' in d:
        return 6
    # VIBE (Siemens)
    if 'vibe' in d and 'cor' in d:
        return 7
    if 'vibe' in d:
        return 8
    # Dixon variants
    if 'dixon' in d:
        return 9
    # LAVA (GE)
    if 'lava' in d:
        return 10
    # Dynamic contrast
    if 'dynamic' in d:
        return 11
    # Generic post-contrast
    if 'gad' in d or 'contrast' in d:
        return 12
    if 't1' in d:
        return 15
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

    # Check which accessions actually have T1 images (processed PNGs)
    has_t1 = set()
    if os.path.exists(T1_IMAGES_DIR):
        for acc in accessions:
            acc_dir = os.path.join(T1_IMAGES_DIR, acc)
            if os.path.isdir(acc_dir):
                pngs = [f for f in os.listdir(acc_dir) if f.endswith('.png')]
                if len(pngs) > 0:
                    has_t1.add(acc)
    print(f"Accessions with T1 PNGs: {len(has_t1)}")
    no_t1_count = len(accessions) - len(has_t1)
    print(f"Accessions without T1: {no_t1_count}")

    # Query DB for all MR series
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
    print(f"Total MR series rows: {len(rows)}")

    # Group T1 series by accession
    acc_t1_series = {}
    for acc, desc, sid in rows:
        if not desc:
            continue
        if is_t1_series(desc):
            if acc not in acc_t1_series:
                acc_t1_series[acc] = []
            acc_t1_series[acc].append(desc)

    print(f"Accessions with T1-like series in DB: {len(acc_t1_series)}")

    # For each accession, pick the primary T1
    primary_group_counts = {}

    for acc in accessions:
        if acc not in has_t1:
            # No T1 available for this exam
            group = "No T1 (model uses T2 only)"
        elif acc in acc_t1_series:
            # Pick highest priority T1
            candidates = acc_t1_series[acc]
            best = min(candidates, key=t1_priority)
            group = smart_group_t1(best)
        else:
            # Has T1 PNGs but no matching DB entry
            group = "Pre-processed NIfTI (no DB match)"

        primary_group_counts[group] = primary_group_counts.get(group, 0) + 1

    # Sort
    sorted_groups = sorted(primary_group_counts.items(), key=lambda x: -x[1])

    total = sum(v for _, v in sorted_groups)
    print(f"\n=== PRIMARY T1 per exam (total={total}, should be {len(accessions)}) ===")
    print(f"{'Group':<40} {'Count':>6} {'%':>7}")
    print("-" * 57)
    for group, count in sorted_groups:
        print(f"{group:<40} {count:>6} {100*count/total:>6.1f}%")

    # Save JSON
    stats = {
        "total": total,
        "has_t1": len(has_t1),
        "no_t1": no_t1_count,
        "primary_t1_groups": {g: c for g, c in sorted_groups},
    }

    json_path = os.path.join(OUTPUT_DIR, "primary_t1_stats.json")
    with open(json_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\nSaved to: {json_path}")

    # Generate barplot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        # Filter out tiny groups for readability
        plot_groups = [(g, c) for g, c in sorted_groups if c >= 10]

        fig, ax = plt.subplots(figsize=(11, 5))

        labels = [g for g, _ in plot_groups]
        counts = [c for _, c in plot_groups]

        colors = ['#8B0000' if 'No T1' in g else '#015c68' if c > 500 else '#028090'
                  for g, c in plot_groups]

        bars = ax.barh(range(len(labels)), counts, color=colors, edgecolor='white', height=0.7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=11)
        ax.set_xlabel('Number of Exams (one per case)', fontsize=12)
        ax.set_title(f'Primary T1 Post-Contrast Sequence Per Exam (n={total:,})', fontsize=14,
                     fontweight='bold', pad=15)
        ax.invert_yaxis()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        for bar, val in zip(bars, counts):
            ax.text(bar.get_width() + max(counts)*0.015, bar.get_y() + bar.get_height()/2,
                    f'{val:,}', va='center', fontsize=10, fontweight='bold')

        plt.tight_layout()
        png_path = os.path.join(OUTPUT_DIR, "primary_t1_barplot.png")
        plt.savefig(png_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"Saved barplot: {png_path}")
        plt.close()

    except ImportError:
        print("matplotlib not available")

    conn.close()


if __name__ == "__main__":
    main()
