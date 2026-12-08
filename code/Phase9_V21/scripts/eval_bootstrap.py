"""
eval_bootstrap.py - paired bootstrap CI for the macro-AUC difference between two models
=======================================================================================
Same test accessions for both models (paired). Resamples accessions with replacement
N times, computes macro-AUC for each model per resample, records the difference.
Reports each model's mAUC (95% CI) and the diff (95% CI). If the diff CI excludes 0,
the difference is significant; if it spans 0, the models are statistically equivalent.

Usage:
  python eval_bootstrap.py --preds-a v21c_mr_test.csv --preds-b v21bmr_mr_test.csv \
     --truth data/test.csv --modality mr --name-a V21-C --name-b B-MR
"""
import argparse
import csv
import numpy as np
from sklearn.metrics import roc_auc_score

LABELS = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness",
          "ileum_dwi", "ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_comb_sign",
          "ileum_fistula", "colon_inflammation", "ileum_mesenteric_edema"]
N_BOOT = 2000
SEED = 42


def load_truth(path, modality):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if modality != "both" and r.get("modality", "").lower() != modality:
                continue
            out[r["accession_number"]] = [int(float(r[l])) for l in LABELS]
    return out


def load_preds(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["accession_number"]] = [float(r[f"pred_{l}"]) for l in LABELS]
    return out


def macro_auc(Y, P, idx):
    aucs = []
    for j in range(len(LABELS)):
        y = Y[idx, j]
        if len(np.unique(y)) > 1:
            aucs.append(roc_auc_score(y, P[idx, j]))
    return np.mean(aucs) if aucs else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-a", required=True)
    ap.add_argument("--preds-b", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--modality", default="mr")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    args = ap.parse_args()

    truth = load_truth(args.truth, args.modality)
    pa, pb = load_preds(args.preds_a), load_preds(args.preds_b)
    accs = [a for a in truth if a in pa and a in pb]
    Y = np.array([truth[a] for a in accs])
    PA = np.array([pa[a] for a in accs])
    PB = np.array([pb[a] for a in accs])
    n = len(accs)
    print(f"paired bootstrap: {n} scans (modality={args.modality}), {N_BOOT} iters")

    rng = np.random.default_rng(SEED)
    da, db, dd = [], [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        a = macro_auc(Y, PA, idx)
        b = macro_auc(Y, PB, idx)
        da.append(a); db.append(b); dd.append(a - b)
    da, db, dd = np.array(da), np.array(db), np.array(dd)

    def ci(x):
        return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)

    la, ha = ci(da); lb, hb = ci(db); ld, hd = ci(dd)
    print(f"  {args.name_a:8s} mAUC = {np.nanmean(da):.4f}  95% CI [{la:.4f}, {ha:.4f}]")
    print(f"  {args.name_b:8s} mAUC = {np.nanmean(db):.4f}  95% CI [{lb:.4f}, {hb:.4f}]")
    print(f"  diff ({args.name_a}-{args.name_b}) = {np.nanmean(dd):+.4f}  95% CI [{ld:+.4f}, {hd:+.4f}]")
    sig = (ld > 0) or (hd < 0)
    print(f"  -> {'SIGNIFICANT (CI excludes 0)' if sig else 'NOT significant (CI spans 0) = statistically equivalent'}")
    p_b_better = float(np.mean(dd < 0))
    print(f"  P({args.name_b} > {args.name_a}) = {p_b_better:.3f}")


if __name__ == "__main__":
    main()
