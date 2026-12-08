"""Build per-outer-fold clean-CD splits for the nested cross-validation.

For outer fold k: the Stage-1 model must never see any patient in fold k.
  test  = fold k                      (never used in training or early stopping)
  val   = 10% of the patients in the remaining folds (early stopping only)
  train = the rest
Everything is split by patient_id, so no patient crosses train/val/test.
"""
import os, numpy as np, pandas as pd

CLEAN = "/path/to/data/Phase9_V21/clean_cd"
PROD = "/path/to/data/Phase9_V21/data_clean_cd"
OUT = "/path/to/data/Phase9_V21/data_clean_cd_cv5"
rng = np.random.RandomState(42)

prod_cols = list(pd.read_csv(f"{PROD}/train.csv", nrows=1).columns)
full = pd.concat([pd.read_csv(f"{PROD}/{s}.csv", low_memory=False) for s in ("train", "val", "test")],
                 ignore_index=True)
folds = pd.read_csv(f"{CLEAN}/phase1_detection_cd.csv", low_memory=False)[
    ["accession_number", "fold", "patient_id"]]
d = full.merge(folds, on="accession_number", how="left", suffixes=("", "_f"))
assert d.fold.notna().all(), f"{int(d.fold.isna().sum())} studies without a fold"
pid = "patient_id" if "patient_id" in prod_cols else "patient_id_f"
print(f"total {len(d)} studies, {d[pid].nunique()} patients, folds {sorted(d.fold.unique())}")

for k in range(5):
    te = d[d.fold == k]
    rest = d[d.fold != k]
    pats = np.array(sorted(rest[pid].astype(str).unique()))
    rng.shuffle(pats)
    n_val = max(1, int(round(0.10 * len(pats))))
    val_p = set(pats[:n_val])
    va = rest[rest[pid].astype(str).isin(val_p)]
    tr = rest[~rest[pid].astype(str).isin(val_p)]
    # leakage assertions
    for a, b, na, nb in ((tr, va, "train", "val"), (tr, te, "train", "test"), (va, te, "val", "test")):
        ov = set(a[pid].astype(str)) & set(b[pid].astype(str))
        assert not ov, f"fold {k}: {len(ov)} patients span {na}/{nb}"
    fd = f"{OUT}/fold_{k}"
    os.makedirs(fd, exist_ok=True)
    for name, part in (("train", tr), ("val", va), ("test", te)):
        part[prod_cols].to_csv(f"{fd}/{name}.csv", index=False)
    print(f"fold {k}: train {len(tr):5d} ({tr[pid].nunique():4d} pat) | "
          f"val {len(va):4d} ({va[pid].nunique():3d}) | test {len(te):5d} ({te[pid].nunique():4d})  "
          f"[0 patients span any pair]")
print("WROTE", OUT)
