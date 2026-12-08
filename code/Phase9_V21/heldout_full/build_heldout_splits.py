"""build_heldout_splits.py - Stage-1 splits + task registry for the held-out validations and the production seeds
(paper/revision_r1/06_validation_design.md and 07_work_plan.md; D1, D8; decided 22 Oct 2026).

Per held-out experiment (loco_A/B/C, out_3T, ct_GE, ct_PHILIPS; groups.py):
  G     = the held-out exams (tested); patients with any exam in G (or of unsure membership) leave training entirely
  pool  = all exams of the other patients
  outer : train/val = pool (10% of pool patients for early stopping) -> predicts G
  inner j (j = 0..4, shipped fold column): train/val = pool, fold != j (10% patient val) -> predicts pool fold j
          (leakage-free Stage-2 training features; G is never touched)
Production seeds (D8): the existing production split data_clean_cd/{train,val,test}, seeds 42, 43, 44.
Recipe for all = nested_full (DINOv3 only, --no-clinical, --mask-ct-dwi, 40 / 5).

Writes (refuses to overwrite): /path/to/data/Phase9_V21/data_heldout_full/<exp>/<role>/{train,val,test}.csv
(+ <exp>/heldout.csv = accession, patient of G, and <exp>/excluded.csv), heldout_full/models.tsv, splits_manifest.json.
  python heldout_full/build_heldout_splits.py      (Argus01, crohn_vlm, CPU, ~1 min)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groups import SYN, EXPERIMENTS, stage1_table, split_experiment  # noqa: E402

OUT = f"{SYN}/data_heldout_full"
PROD = f"{SYN}/data_clean_cd"
HERE = os.path.dirname(os.path.abspath(__file__))
VAL_FRAC = 0.10
RUN_ROOT = "heldout_full_img"
SEEDS = (42, 43, 44)

if os.path.exists(OUT):
    sys.exit(f"REFUSE: {OUT} exists")
s1 = stage1_table()
cols = [c for c in pd.read_csv(f"{SYN}/data_clean_cd_cv5/fold_0/train.csv", nrows=1).columns]


def patient_val(df, seed):
    pats = np.array(sorted(df.pid.unique()))
    np.random.RandomState(seed).shuffle(pats)
    val_p = set(pats[:max(1, int(round(VAL_FRAC * len(pats))))])
    return df[~df.pid.isin(val_p)], df[df.pid.isin(val_p)]


def write(d, tr, va, te):
    os.makedirs(d)
    for name, part in (("train", tr), ("val", va), ("test", te)):
        part[cols].to_csv(f"{d}/{name}.csv", index=False)


reg, man, task = [], {"val_frac": VAL_FRAC, "experiments": {}}, 0
# production seeds: existing split, nothing written
p = {s: pd.read_csv(f"{PROD}/{s}.csv", low_memory=False) for s in ("train", "val", "test")}
for s in SEEDS:
    reg.append((task, "prod", f"seed_{s}", s, PROD, f"{RUN_ROOT}/prod/seed_{s}")); task += 1
man["experiments"]["prod"] = {k: int(len(v)) for k, v in p.items()}

for ei, exp in enumerate(EXPERIMENTS):
    test, pool, n_excl = split_experiment(s1, exp)
    G, P = s1[test], s1[pool]
    assert not (set(G.pid) & set(P.pid)), f"{exp}: patient in both G and pool"
    os.makedirs(f"{OUT}/{exp}")
    G[["accession_number", "patient_id"]].to_csv(f"{OUT}/{exp}/heldout.csv", index=False)
    s1[~test & ~pool][["accession_number", "patient_id"]].to_csv(f"{OUT}/{exp}/excluded.csv", index=False)
    tr, va = patient_val(P, 2000 + 10 * ei)
    write(f"{OUT}/{exp}/outer", tr, va, G)
    reg.append((task, exp, "outer", 42, f"{OUT}/{exp}/outer", f"{RUN_ROOT}/{exp}/outer")); task += 1
    m = {"n_heldout": int(len(G)), "heldout_patients": int(G.pid.nunique()),
         "heldout_by_modality": G["mod"].value_counts().to_dict(), "n_excluded_exams": n_excl,
         "n_pool": int(len(P)), "pool_patients": int(P.pid.nunique()),
         "outer": {"train": int(len(tr)), "val": int(len(va))}, "inner": {}}
    for j in range(5):
        pj = P[P.fold != j]
        tr, va = patient_val(pj, 2000 + 10 * ei + j + 1)
        te = P[P.fold == j]
        for a, b in ((tr, va), (tr, te), (va, te), (tr, G), (va, G)):
            assert not (set(a.pid) & set(b.pid)), f"{exp} inner {j}: patient overlap"
        write(f"{OUT}/{exp}/inner_{j}", tr, va, te)
        reg.append((task, exp, f"inner_{j}", 42, f"{OUT}/{exp}/inner_{j}", f"{RUN_ROOT}/{exp}/inner_{j}")); task += 1
        m["inner"][j] = {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))}
    man["experiments"][exp] = m
    print(f"{exp:11s} G {len(G):5d} exams ({G.pid.nunique():4d} pts) {m['heldout_by_modality']} | excluded {n_excl:3d} | "
          f"pool {len(P):5d} | outer train {m['outer']['train']} val {m['outer']['val']}", flush=True)

with open(f"{HERE}/models.tsv", "w") as f:
    f.write("task\texp\trole\tseed\tdata_dir\trun_name\n")
    for r in reg:
        f.write("\t".join(map(str, r)) + "\n")
json.dump(man, open(f"{HERE}/splits_manifest.json", "w"), indent=2, default=int)
print(f"WROTE {OUT}, {HERE}/models.tsv ({len(reg)} models)")
