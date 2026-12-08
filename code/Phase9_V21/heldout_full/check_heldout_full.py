"""check_heldout_full.py - leakage / configuration gate for heldout_full/models.tsv (production seeds + held-out
validations). Read-only. Exit 0 = PASS, 1 = FAIL.

data (every task): 0 accession and 0 patient overlap between train+val and test, and between train and val.
  held-out experiments additionally: 0 accession / 0 patient overlap between train+val and the held-out group G
  (heldout.csv), whatever the role; outer: test == G exactly; inner j: test == pool exams of fold j, train+val folds
  == {0..4} minus j, and no G patient anywhere in train/val/test.
  Patients from the CSVs plus the global patient map of scripts/check_init_overlap.py (conflicts are fatal).
--audit: saved checkpoint: no warm start, data_dir and seed as registered, v21c / film / both, no_clinical,
  clinical_dim 0, every classifier takes the 1,024-d image bag only, mask_ct_dwi, log without "[warm-start] from".

  python heldout_full/check_heldout_full.py [--tasks 0,3] [--audit] [--registry R] [--out report.json]
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from check_init_overlap import build_patient_map, read_csv_ids  # noqa: E402

SYN = "/path/to/data/Phase9_V21"
CKPT_ROOT = f"{SYN}/checkpoints"
LOG_DIR = "/path/to/code/Phase9_V21/logs"
HOLD = f"{SYN}/data_heldout_full"
FUSED_DIM = 1024


def ids(path, pmap):
    df = read_csv_ids(path)
    df["pid"] = df.accession_number.map(pmap).fillna(df.get("patient_id", ""))
    if "fold" in df.columns:
        df["fold"] = df["fold"].astype(float).astype(int)
    return df


def check_data(m, pmap, cohort):
    d = m.data_dir
    tr, va, te = (ids(f"{d}/{s}.csv", pmap) for s in ("train", "val", "test"))
    trv = pd.concat([tr, va])
    r = {"task": int(m.task), "exp": m.exp, "role": m.role, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    ok = True
    for name, a, b in (("trainval_test", trv, te), ("train_val", tr, va)):
        r[f"{name}_acc"] = len(set(a.accession_number) & set(b.accession_number))
        r[f"{name}_pat"] = len(set(a.pid) & set(b.pid))
        ok &= r[f"{name}_acc"] == 0 and r[f"{name}_pat"] == 0
    r["unmapped"] = int((trv.pid == "").sum() + (te.pid == "").sum())
    ok &= r["unmapped"] == 0
    if m.exp != "prod":
        G = ids(f"{HOLD}/{m.exp}/heldout.csv", pmap)
        gp = set(G.pid)
        r["trainval_G_acc"] = len(set(trv.accession_number) & set(G.accession_number))
        r["trainval_G_pat"] = len(set(trv.pid) & gp)
        ok &= r["trainval_G_acc"] == 0 and r["trainval_G_pat"] == 0
        if m.role == "outer":
            r["test_is_G"] = set(te.accession_number) == set(G.accession_number)
            ok &= r["test_is_G"]
        else:
            j = int(m.role.split("_")[1])
            excl = set(read_csv_ids(f"{HOLD}/{m.exp}/excluded.csv").accession_number)
            pool = cohort[~cohort.accession_number.isin(set(G.accession_number) | excl)]
            r["test_is_pool_fold"] = set(te.accession_number) == set(pool.loc[pool.fold == j, "accession_number"])
            r["trainval_folds"] = sorted(set(trv.fold))
            r["test_G_pat"] = len(set(te.pid) & gp)
            ok &= r["test_is_pool_fold"] and r["trainval_folds"] == sorted(set(range(5)) - {j}) and r["test_G_pat"] == 0
    r["data_pass"] = bool(ok)
    return r


def check_ckpt(m):
    import torch
    path = f"{CKPT_ROOT}/{m.run_name}/best_model.pt"
    if not os.path.exists(path):
        return {"ckpt_pass": False, "error": "missing checkpoint"}
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    a, sd = ck.get("args", {}), ck["model_state_dict"]
    clf_in = sorted({int(v.shape[1]) for n, v in sd.items() if n.startswith("classifiers.") and n.endswith(".0.weight")})
    n_clf = sum(1 for n in sd if n.startswith("classifiers.") and n.endswith(".0.weight"))
    found = warm = 0
    for f in os.listdir(LOG_DIR):
        if f.startswith("hfull_train_") and f.endswith(f"_{int(m.task)}.out"):
            txt = open(os.path.join(LOG_DIR, f), errors="replace").read()
            if f"run={m.run_name}" in txt:
                found += 1; warm += txt.count("[warm-start] from")
    checks = {"no_warm_start": not a.get("warm_start"),
              "data_dir": os.path.normpath(a.get("data_dir", "")) == os.path.normpath(m.data_dir),
              "seed": int(a.get("seed", -1)) == int(m.seed),
              "arch": a.get("arch") == "v21c" and ck.get("conditioning") == "film" and a.get("modality") == "both",
              "no_clinical": a.get("no_clinical") is True and ck.get("clinical_dim") == 0,
              "classifiers_image_only": clf_in == [FUSED_DIM] and n_clf == 10,
              "mask_ct_dwi": a.get("mask_ct_dwi") is True, "log_found": found > 0, "log_no_warm_start": warm == 0}
    out = {"epoch": ck.get("epoch"), "val_macro_auc": ck.get("val_macro_auc"), "checks": checks,
           "ckpt_pass": all(checks.values())}
    del ck
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks"); ap.add_argument("--audit", action="store_true")
    ap.add_argument("--registry"); ap.add_argument("--out")
    a = ap.parse_args()
    reg = pd.read_csv(a.registry or f"{HERE}/models.tsv", sep="\t")
    if a.tasks:
        reg = reg[reg.task.isin([int(x) for x in a.tasks.split(",")])]
    pmap = build_patient_map(range(5))
    cohort = pd.concat([ids(f"{SYN}/data_clean_cd_cv5/fold_0/{s}.csv", pmap) for s in ("train", "val", "test")])
    all_ok, rows = True, []
    for m in reg.itertuples():
        r = check_data(m, pmap, cohort)
        ok = r["data_pass"]
        msg = (f"task {r['task']:2d} {r['exp']:<10} {r['role']:<8} train {r['n_train']:5d} val {r['n_val']:4d} test "
               f"{r['n_test']:5d} | trainval-test {r['trainval_test_acc']}/{r['trainval_test_pat']}"
               + (f" | trainval-G {r['trainval_G_acc']}/{r['trainval_G_pat']}" if m.exp != "prod" else "")
               + f" | data {'PASS' if ok else 'FAIL ' + json.dumps({k: v for k, v in r.items() if k not in ('exp', 'role')})}")
        if a.audit:
            c = check_ckpt(m); r.update(c); ok &= c["ckpt_pass"]
            msg += f" | ckpt ep {c.get('epoch')} val {c.get('val_macro_auc')} {'PASS' if c['ckpt_pass'] else 'FAIL ' + str(c.get('checks', c.get('error')))}"
        r["pass"] = bool(ok); all_ok &= ok; rows.append(r)
        print(msg, flush=True)
    print("\nRESULT:", "PASS" if all_ok else "FAIL")
    if a.out:
        json.dump({"pass": all_ok, "audit": a.audit, "models": rows}, open(a.out, "w"), indent=2, default=str)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
