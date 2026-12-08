"""check_nested_full.py - leakage / configuration gate for the 25-model fully nested Stage 1.

For every model in nested_full/models.tsv (or --tasks) it asserts:
  data   : 0 accession and 0 patient overlap between the model's train+val (val drives early stopping) and
           (a) its outer test fold k and (b) the fold it predicts (fold k for an outer model, fold j for inner (k, j));
           train+val = exactly the expected folds (fold column); test.csv = exactly the predicted fold; no train/val
           patient overlap; every patient sits in one fold. Patient ids from the CSVs plus the global patient map of
           scripts/check_init_overlap.py (a disagreement anywhere is fatal).
  init   : declared init = public DINOv3 pretrained only (no warm start).
  --audit: the saved checkpoint itself: args.warm_start empty, args.data_dir = registry, arch v21c / film / both,
           args.no_clinical and args.mask_ct_dwi set, ckpt clinical_dim 0 and every classifier's first layer takes
           exactly the 1024-d image bag (no clinical columns), training log free of "[warm-start] from".
Exit 0 = PASS, 1 = FAIL. Read-only.

  python nested_full/check_nested_full.py [--tasks 0,5,6] [--audit] [--out report.json]
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from check_init_overlap import build_patient_map, read_csv_ids, training_ids  # noqa: E402

SYN = "/path/to/data/Phase9_V21"
CV5 = f"{SYN}/data_clean_cd_cv5"
CKPT_ROOT = f"{SYN}/checkpoints"
LOG_DIR = "/path/to/code/Phase9_V21/logs"
FUSED_DIM = 1024  # 2 x HIDDEN_DIM image bag; + 13 when clinical input is on


def load_registry(path=None):
    return pd.read_csv(path or f"{HERE}/models.tsv", sep="\t")


def fold_table():
    """accession -> fold, patient from the full cohort (fold_0 train+val+test)."""
    f = pd.concat([read_csv_ids(f"{CV5}/fold_0/{s}.csv") for s in ("train", "val", "test")])
    f["fold"] = f["fold"].astype(float).astype(int)
    return f


def check_data(m, ft, pmap):
    k, pf = int(m.outer), int(m.pred_fold)
    exp_train_folds = set(range(5)) - {k, pf}
    d = m.data_dir
    csvs = [f"{d}/train.csv", f"{d}/val.csv"]
    accs, pids, unmapped = training_ids(csvs, None, pmap)
    tr = read_csv_ids(f"{d}/train.csv"); va = read_csv_ids(f"{d}/val.csv"); te = read_csv_ids(f"{d}/test.csv")
    fold_of = dict(zip(ft.accession_number, ft.fold))
    held = {"outer_test_fold": k, "predicted_fold": pf}
    out, ok = {"task": int(m.task), "outer": k, "role": m.role, "n_train_val": len(accs),
               "n_train_val_patients": len(pids), "unmapped": len(unmapped)}, not unmapped
    for name, f in held.items():
        sub = ft[ft.fold == f]
        a_ov = accs & set(sub.accession_number)
        p_ov = pids & set(sub.patient_id)
        out[f"{name}_acc_overlap"], out[f"{name}_pat_overlap"] = len(a_ov), len(p_ov)
        ok &= not a_ov and not p_ov
    # outer model: pred_fold == k, so the expected training folds are folds != k
    got_folds = {fold_of.get(a) for a in accs}
    out["train_val_folds"] = sorted(x for x in got_folds if x is not None)
    out["train_val_folds_ok"] = got_folds == exp_train_folds
    ok &= out["train_val_folds_ok"]
    out["test_is_predicted_fold"] = set(te.accession_number) == set(ft.loc[ft.fold == pf, "accession_number"])
    out["train_val_patient_overlap"] = len(set(tr.patient_id) & set(va.patient_id))
    ok &= out["test_is_predicted_fold"] and out["train_val_patient_overlap"] == 0
    out["data_pass"] = bool(ok)
    return out


def check_ckpt(m):
    import torch
    path = f"{CKPT_ROOT}/{m.run_name}/best_model.pt"
    r = {"ckpt": path}
    if not os.path.exists(path):
        r["ckpt_pass"] = False; r["error"] = "missing checkpoint"
        return r
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    sd = ck["model_state_dict"]
    clf_in = sorted({int(v.shape[1]) for n, v in sd.items()
                     if n.startswith("classifiers.") and n.endswith(".0.weight")})
    n_clf = sum(1 for n in sd if n.startswith("classifiers.") and n.endswith(".0.weight"))
    r.update({"epoch": ck.get("epoch"), "val_macro_auc": ck.get("val_macro_auc"),
              "warm_start": a.get("warm_start"), "data_dir": a.get("data_dir"), "arch": a.get("arch"),
              "conditioning": ck.get("conditioning"), "modality": a.get("modality"),
              "no_clinical": a.get("no_clinical"), "mask_ct_dwi": a.get("mask_ct_dwi"),
              "ckpt_clinical_dim": ck.get("clinical_dim"), "classifier_in_dims": clf_in, "n_classifiers": n_clf,
              "epochs": a.get("epochs"), "patience": a.get("patience")})
    checks = {"no_warm_start": not a.get("warm_start"),
              "data_dir": os.path.normpath(a.get("data_dir", "")) == os.path.normpath(m.data_dir),
              "arch": a.get("arch") == "v21c" and ck.get("conditioning") == "film" and a.get("modality") == "both",
              "no_clinical": a.get("no_clinical") is True and ck.get("clinical_dim") == 0,
              "classifiers_image_only": clf_in == [FUSED_DIM] and n_clf == 10,
              "mask_ct_dwi": a.get("mask_ct_dwi") is True}
    # training log of this run (the .out of the sbatch task) must not report a warm start
    logs = [os.path.join(LOG_DIR, f) for f in os.listdir(LOG_DIR)
            if f.startswith("nfull_train_") and f.endswith(f"_{int(m.task)}.out")]
    warm_lines, found = 0, 0
    for lf in logs:
        with open(lf, errors="replace") as fh:
            txt = fh.read()
        if f"run={m.run_name}" in txt:
            found += 1
            warm_lines += txt.count("[warm-start] from")
    checks["log_found"] = found > 0
    checks["log_no_warm_start"] = warm_lines == 0
    r["checks"] = checks
    r["ckpt_pass"] = all(checks.values())
    del ck
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", help="comma list of task ids (default all 25)")
    ap.add_argument("--audit", action="store_true", help="also audit the saved checkpoints")
    ap.add_argument("--out", help="JSON report path")
    ap.add_argument("--registry", help="models.tsv to check (default nested_full/models.tsv)")
    ap.add_argument("--ckpt-only", action="store_true", help="audit checkpoints only (dry run on a tiny subset)")
    a = ap.parse_args()
    reg = load_registry(a.registry)
    if a.tasks:
        reg = reg[reg.task.isin([int(x) for x in a.tasks.split(",")])]
    pmap = build_patient_map(range(5))
    ft = fold_table()
    ft["patient_id"] = ft.accession_number.map(pmap).fillna(ft.patient_id)
    pf = ft.groupby("patient_id").fold.nunique()
    all_ok = bool((pf == 1).all())
    print(f"patient map {len(pmap)} accessions; cohort {len(ft)} studies; patients in >1 fold: {int((pf > 1).sum())}")
    print("declared init for every model: facebook/dinov3-vitb16-pretrain-lvd1689m (external, no patient data)")
    rows = []
    for m in reg.itertuples():
        if a.ckpt_only:
            r, ok, msg = {"task": int(m.task), "role": m.role}, True, f"task {int(m.task)} {m.role} (data check skipped)"
        else:
            r = check_data(m, ft, pmap)
            ok = r["data_pass"]
            msg = (f"task {r['task']:2d} outer {r['outer']} {r['role']:<8} train+val {r['n_train_val']:5d} studies "
                   f"{r['n_train_val_patients']:5d} pts folds {r['train_val_folds']} | overlap with outer fold "
                   f"{r['outer_test_fold_acc_overlap']}/{r['outer_test_fold_pat_overlap']} (acc/pts), with predicted "
                   f"fold {r['predicted_fold_acc_overlap']}/{r['predicted_fold_pat_overlap']} | test=fold "
                   f"{r['test_is_predicted_fold']} | data {'PASS' if ok else 'FAIL'}")
        if a.audit:
            c = check_ckpt(m)
            r.update(c)
            ok &= c["ckpt_pass"]
            msg += (f" | ckpt ep {c.get('epoch')} val {c.get('val_macro_auc')} "
                    f"{'PASS' if c['ckpt_pass'] else 'FAIL ' + str(c.get('checks', c.get('error')))}")
        r["pass"] = bool(ok)
        all_ok &= ok
        rows.append(r)
        print(msg)
    print("\nRESULT:", "PASS" if all_ok else "FAIL")
    if a.out:
        json.dump({"pass": all_ok, "audit": a.audit, "models": rows}, open(a.out, "w"), indent=2, default=str)
        print("WROTE ->", a.out)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
