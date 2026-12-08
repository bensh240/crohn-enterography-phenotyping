"""build_nested_full_splits.py - Stage-1 splits for the FULLY nested end-to-end evaluation (D1, Oct 2026).

Design (decided 21 Oct 2026). Outer folds = the shipped `fold` column (5 patient-level folds).
For each outer fold k:
  outer model (k)    : trained on folds != k, early stopping on 10% of their patients, predicts fold k.
                       = the existing data_clean_cd_cv5/fold_k split (scripts/build_nestedcv_cd.py), reused as is.
  inner model (k, j) : for every j != k, trained on folds not in {k, j} (10% of their patients for early
                       stopping), predicts fold j. Fold k is never touched. These give leakage-free Stage-2
                       TRAINING features for outer fold k; the outer model gives its TEST features.
5 + 20 = 25 Stage-1 trainings. Every split is by patient_id.

Writes (new paths only, refuses to overwrite):
  /path/to/data/Phase9_V21/data_nested_full/outer_{k}/inner_{j}/{train,val,test}.csv
  Phase9_V21/nested_full/models.tsv          task registry read by the sbatch scripts (no identifiers)
  Phase9_V21/nested_full/splits_manifest.json counts only

Run on Argus01 (crohn_vlm, CPU, seconds):  python nested_full/build_nested_full_splits.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

SYN = "/path/to/data/Phase9_V21"
CV5 = f"{SYN}/data_clean_cd_cv5"
OUT = f"{SYN}/data_nested_full"
HERE = os.path.dirname(os.path.abspath(__file__))
VAL_FRAC = 0.10            # as build_nestedcv_cd.py
RUN_ROOT = "nested_full_img"  # checkpoints/<RUN_ROOT>/outer_k/<role>, predictions/<RUN_ROOT>/outer_k/<role>_<mod>.csv

if os.path.exists(OUT):
    sys.exit(f"REFUSE: {OUT} exists (never overwrite splits that models may have been trained on)")

# the full cohort = fold_0 train + val + test (the three parts partition all studies)
parts = {s: pd.read_csv(f"{CV5}/fold_0/{s}.csv", low_memory=False) for s in ("train", "val", "test")}
cols = list(parts["train"].columns)
full = pd.concat(parts.values(), ignore_index=True)
full["patient_id"] = full["patient_id"].astype(str)
assert full.accession_number.is_unique, "duplicate accession in the cohort"
assert full["fold"].notna().all()
full["fold"] = full["fold"].astype(int)
pf = full.groupby("patient_id")["fold"].nunique()
assert (pf == 1).all(), f"{int((pf > 1).sum())} patients span more than one fold"
print(f"cohort: {len(full)} studies, {full.patient_id.nunique()} patients, folds {sorted(full.fold.unique())}")

# the outer splits must be exactly 'folds != k' / 'fold k' of this same table
for k in range(5):
    fk = {s: pd.read_csv(f"{CV5}/fold_{k}/{s}.csv", low_memory=False) for s in ("train", "val", "test")}
    te = set(fk["test"].accession_number)
    trv = set(fk["train"].accession_number) | set(fk["val"].accession_number)
    assert te == set(full.loc[full.fold == k, "accession_number"]), f"outer {k}: test != fold {k}"
    assert trv == set(full.loc[full.fold != k, "accession_number"]), f"outer {k}: train+val != folds != {k}"
    pv = set(fk["val"].patient_id.astype(str)); pt = set(fk["train"].patient_id.astype(str))
    assert not (pv & pt), f"outer {k}: train/val patient overlap"

manifest, reg = {"cohort_studies": int(len(full)), "cohort_patients": int(full.patient_id.nunique()),
                 "val_frac": VAL_FRAC, "models": []}, []
task = 0
for k in range(5):
    fk_tr = pd.read_csv(f"{CV5}/fold_{k}/train.csv", low_memory=False)
    fk_va = pd.read_csv(f"{CV5}/fold_{k}/val.csv", low_memory=False)
    reg.append((task, k, "outer", k, f"{CV5}/fold_{k}", f"{RUN_ROOT}/outer_{k}/outer"))
    manifest["models"].append({"task": task, "outer": k, "role": "outer", "pred_fold": k,
                               "train_folds": [f for f in range(5) if f != k],
                               "n_train": int(len(fk_tr)), "n_val": int(len(fk_va)),
                               "n_test": int((full.fold == k).sum()), "split_source": "data_clean_cd_cv5 (reused)"})
    task += 1
for k in range(5):
    for j in [f for f in range(5) if f != k]:
        rng = np.random.RandomState(1000 + 10 * k + j)   # fixed, distinct per (k, j)
        te = full[full.fold == j]
        rest = full[~full.fold.isin([k, j])]
        pats = np.array(sorted(rest.patient_id.unique()))
        rng.shuffle(pats)
        val_p = set(pats[:max(1, int(round(VAL_FRAC * len(pats))))])
        va = rest[rest.patient_id.isin(val_p)]
        tr = rest[~rest.patient_id.isin(val_p)]
        heldout_k = set(full.loc[full.fold == k, "patient_id"])
        for a, b, na, nb in ((tr, va, "train", "val"), (tr, te, "train", "test"), (va, te, "val", "test")):
            ov = set(a.patient_id) & set(b.patient_id)
            assert not ov, f"({k},{j}): {len(ov)} patients span {na}/{nb}"
        for a, na in ((tr, "train"), (va, "val")):
            assert not (set(a.patient_id) & heldout_k), f"({k},{j}): outer fold {k} patient in inner {na}"
        d = f"{OUT}/outer_{k}/inner_{j}"
        os.makedirs(d)
        for name, part in (("train", tr), ("val", va), ("test", te)):
            part[cols].to_csv(f"{d}/{name}.csv", index=False)
        reg.append((task, k, f"inner_{j}", j, d, f"{RUN_ROOT}/outer_{k}/inner_{j}"))
        manifest["models"].append({"task": task, "outer": k, "role": f"inner_{j}", "pred_fold": j,
                                   "train_folds": sorted(set(range(5)) - {k, j}),
                                   "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                                   "n_train_patients": int(tr.patient_id.nunique()),
                                   "n_val_patients": int(va.patient_id.nunique()),
                                   "train_modality": tr.modality.value_counts().to_dict(),
                                   "split_source": f"RandomState({1000 + 10 * k + j}) 10% patient val"})
        print(f"outer {k} inner {j}: train {len(tr):5d} ({tr.patient_id.nunique():4d} pts) | val {len(va):4d} "
              f"({va.patient_id.nunique():3d}) | test=fold {j} {len(te):5d}  [0 overlap, fold {k} untouched]")
        task += 1

with open(f"{HERE}/models.tsv", "w") as f:
    f.write("task\touter\trole\tpred_fold\tdata_dir\trun_name\n")
    for r in reg:
        f.write("\t".join(map(str, r)) + "\n")
json.dump(manifest, open(f"{HERE}/splits_manifest.json", "w"), indent=2)
print(f"WROTE {OUT} (20 inner splits), {HERE}/models.tsv ({len(reg)} models), splits_manifest.json")
