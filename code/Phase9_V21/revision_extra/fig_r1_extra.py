"""fig_r1_extra.py - two small R1 supplement inputs (28 Oct 2026). New output only.

1. Fold-level C-index by modality (Supplementary Table S7): stored fully nested OOF risks, outer folds of
   nested_designs(); gate: the all-modality fold C equals nested_full_img_stage2.json fold_c (< 1e-9) for every
   outcome and feature set.
2. ROC curves (Supplementary Figs. S4, S5): production seed 42, confirmed-CD test split, per finding and modality;
   gate: AUC = heldout_full_prod_seeds.json (< 1e-12).

  CROHN_OUTCOMES_VERSION=v3 python revision_extra/fig_r1_extra.py           (argus01, CPU)
Writes clean_cd/v3_outcomes/fig_r1/fig_r1_extra.json (refuses to overwrite); FIG_R1_TEST_DIR=<dir> writes there.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nested_full"))
from stage2_common import (SYN, OUT_DIR, COHORT, OUTCOMES_VERSION, LAB10, P10, OUTCOMES, PRED_ROOT,  # noqa: E402
                           load_surv, outcome_arrays, cidx, nested_designs, oof_csv)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
assert OUTCOMES_VERSION == "v3" and COHORT in ("all", "labfix")
OUT = f"{os.environ.get('FIG_R1_TEST_DIR') or OUT_DIR + '/fig_r1'}/fig_r1_extra.json"
if os.path.exists(OUT):
    sys.exit(f"REFUSE: {OUT} exists")


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


raw = load_surv().reset_index(drop=True)
designs = nested_designs(raw)
oof = pd.read_csv(oof_csv())
assert (oof.accession_number.astype(str).to_numpy() == raw.accession_number.to_numpy()).all()
REF = json.load(open(f"{OUT_DIR}/nested_full_img_stage2.json"))
PROD = json.load(open(f"{OUT_DIR}/heldout_full_prod_seeds.json"))
mod = raw.modality.to_numpy()
res = {"config": {"outcomes_version": OUTCOMES_VERSION, "fold_c": "stored fully nested OOF risks, outer folds",
                  "roc": "production seed 42, confirmed-CD test split"}, "fold_c": {}, "roc": {}}

for o in OUTCOMES:
    e, t = outcome_arrays(raw, o)
    res["fold_c"][o] = {}
    for fs in ("clinical", "imaging9", "combined9"):
        r = oof[f"risk_{o}_{fs}"].to_numpy()
        d = {"all": [], "mr": [], "ct": []}
        for k, (tr, te) in designs.items():
            idx = te.index.to_numpy()
            idx = idx[np.isfinite(t[idx]) & (t[idx] > 0)]
            d["all"].append(cidx(e[idx], t[idx], r[idx]))
            for m in ("mr", "ct"):
                s = idx[mod[idx] == m]
                d[m].append(cidx(e[s], t[s], r[s]))
        ref = REF[o][fs]["fold_c"]
        assert np.max(np.abs(np.array(d["all"]) - np.array(ref))) < 1e-9, (o, fs, d["all"], ref)
        res["fold_c"][o][fs] = {m: {"fold_c": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                                for m, v in d.items()}
        print(f"{o} {fs}: fold C gate pass; mr {np.mean(d['mr']):.3f} +/- {np.std(d['mr'], ddof=1):.3f}, "
              f"ct {np.mean(d['ct']):.3f} +/- {np.std(d['ct'], ddof=1):.3f}")

split_te = pd.read_csv(f"{SYN}/data_clean_cd/test.csv", low_memory=False)
split_te["accession_number"] = norm(split_te.accession_number)
P = pd.concat([pd.read_csv(f"{SYN}/predictions/heldout_full_img/prod/seed_42_test_{m}.csv") for m in ("mr", "ct")])
P["accession_number"] = norm(P.accession_number)
te = split_te.merge(P[["accession_number"] + P10], on="accession_number", validate="one_to_one")
te = te[te.IBD_subtype.astype(str).str.upper() == "CD"]
for m in ("mr", "ct"):
    tm = te[te.modality == m]
    res["roc"][m] = {"n": int(len(tm))}
    for l in LAB10:
        if m == "ct" and l == "ileum_dwi":
            continue
        y, s = tm[l].astype(int).to_numpy(), tm[f"pred_{l}"].to_numpy()
        auc = roc_auc_score(y, s)
        assert abs(auc - PROD["per_seed"]["42"]["detection"]["CD"][m]["per_label"][l]["auc"]) < 1e-12, (m, l)
        fpr, tpr, _ = roc_curve(y, s)
        res["roc"][m][l] = {"auc": float(auc), "n_pos": int(y.sum()), "fpr": fpr.tolist(), "tpr": tpr.tolist()}
    print(f"roc {m}: n {len(tm)}, AUC gates pass")

json.dump(res, open(OUT, "w"), indent=1, default=float)
print("WROTE", OUT)
