"""
eval_mauc.py - Stage-1 finding-detection mAUC from a predictions CSV vs ground truth
====================================================================================
Joins a predictions CSV (pred_<label>, from run_inference_v21.py) with the dataset
CSV that holds the true labels (test.csv), and reports per-finding AUC + macro AUC.
CPU only (sklearn) -> safe on argus01.

Usage:
  python eval_mauc.py --preds .../v21c_mr_test.csv --truth .../data/test.csv --modality mr
"""
import argparse
import csv
import numpy as np
from sklearn.metrics import roc_auc_score

LABELS = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness",
          "ileum_dwi", "ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_comb_sign",
          "ileum_fistula", "colon_inflammation", "ileum_mesenteric_edema"]


def load_truth(path, modality):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if modality != "both" and r.get("modality", "").lower() != modality:
                continue
            out[r["accession_number"]] = {l: int(float(r[l])) for l in LABELS}
    return out


def load_preds(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["accession_number"]] = {l: float(r[f"pred_{l}"]) for l in LABELS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--modality", default="mr")
    args = ap.parse_args()

    truth = load_truth(args.truth, args.modality)
    preds = load_preds(args.preds)
    accs = [a for a in preds if a in truth]
    print(f"matched {len(accs)} scans (modality={args.modality})")

    aucs = []
    for l in LABELS:
        y = np.array([truth[a][l] for a in accs])
        p = np.array([preds[a][l] for a in accs])
        if len(np.unique(y)) > 1:
            auc = roc_auc_score(y, p)
        else:
            auc = float("nan")
        aucs.append(auc)
        print(f"  {l:32s} AUC={auc:.4f}  (pos={int(y.sum())}/{len(y)})")
    macro = np.nanmean(aucs)
    print(f"  {'MACRO AUC':32s} {macro:.4f}")
    # binary disease (any finding)
    yb = np.array([1 if any(truth[a][l] for l in LABELS) else 0 for a in accs])
    pb = np.array([max(preds[a][l] for l in LABELS) for a in accs])
    if len(np.unique(yb)) > 1:
        print(f"  {'Binary disease AUC':32s} {roc_auc_score(yb, pb):.4f}")


if __name__ == "__main__":
    main()
