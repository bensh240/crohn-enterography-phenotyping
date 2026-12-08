"""check_init_overlap.py - pre-flight / audit gate for the nested end-to-end Stage-1 CV.

For every outer fold k it asserts ZERO accession and ZERO patient overlap between
    fold_k/test.csv
and the training data (train + val, since val drives early stopping) of
    (1) the fold's own Stage-1 run (fold_k/train.csv + fold_k/val.csv), and
    (2) EVERY checkpoint in the initialisation chain of that fold
        (warm-start checkpoint, its own warm-start, ... down to an external
        pretrained backbone that never saw our patients).

Two ways to describe the init chain (they can be combined):
  --spec SPEC.json            declared chain, checked BEFORE training (pre-flight gate)
  --audit-ckpts PATTERN       actual fold checkpoints (with {k}); the chain is read
                              from each checkpoint's saved args (warm_start, data_dir)
                              and followed recursively (post-hoc audit, needs torch)

Exit code 0 = PASS (all folds clean), 1 = FAIL. Read-only: never writes next to the data.

Patient mapping: patient_id from the fold CSVs (all 7,170 clean-CD studies) plus
Phase9_V21/data/v21_master_table.csv (covers most non-cohort studies, e.g. the
Phase-6 MR studies V20 trained on that were later excluded). Training studies that
cannot be mapped to a patient make the check FAIL unless --unmapped warn.

Run on Argus01 (crohn_vlm env, CPU, a few seconds; --audit-ckpts ~1 min):
  python scripts/check_init_overlap.py --spec nested_clean/specs/current_v20.json   # expect FAIL
  python scripts/check_init_overlap.py --spec nested_clean/specs/option_b.json      # expect PASS
  python scripts/check_init_overlap.py \
      --audit-ckpts /path/to/data/Phase9_V21/checkpoints/nestedcv_cd/fold_{k}/a2/best_model.pt
"""
import argparse
import json
import os
import sys

import pandas as pd

SYN = "/path/to/data"
FOLD_DIR = f"{SYN}/Phase9_V21/data_clean_cd_cv5/fold_{{k}}"
MASTER_TABLE = f"{SYN}/Phase9_V21/data/v21_master_table.csv"
V21_DATA_DIR = f"{SYN}/Phase9_V21/data"   # train_mil_v21.py default when --data-dir ''

# Checkpoints whose training data is not recorded inside the checkpoint.
# path -> list of CSVs it was trained/early-stopped on.
KNOWN_TRAINING_DATA = {
    f"{SYN}/Phase8_DINOv3_V20/checkpoints/v20_dinov3/best_model.pt": [
        f"{SYN}/Phase6_Binary_Classification/multilabel_data_v4/train_multilabel.csv",
        f"{SYN}/Phase6_Binary_Classification/multilabel_data_v4/val_multilabel.csv",
    ],
}
# Initialisations that contain no patient data at all.
EXTERNAL_PRETRAINED = {"facebook/dinov3-vitb16-pretrain-lvd1689m"}


def norm_pid(s):
    return s.fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def read_csv_ids(path, modality=None):
    df = pd.read_csv(path, dtype=str, low_memory=False)
    if modality and "modality" in df.columns:
        df = df[df["modality"].str.lower() == modality]
    df["accession_number"] = df["accession_number"].str.strip()
    if "patient_id" in df.columns:
        df["patient_id"] = norm_pid(df["patient_id"])
    return df


def build_patient_map(folds):
    frames = []
    for k in folds:
        d = FOLD_DIR.format(k=k)
        for s in ("train", "val", "test"):
            frames.append(read_csv_ids(f"{d}/{s}.csv")[["accession_number", "patient_id"]])
    if os.path.exists(MASTER_TABLE):
        frames.append(read_csv_ids(MASTER_TABLE)[["accession_number", "patient_id"]])
    m = pd.concat(frames)
    m = m[m["patient_id"] != ""].drop_duplicates()
    conflict = m.groupby("accession_number")["patient_id"].nunique()
    conflict = conflict[conflict > 1]
    if len(conflict):
        raise SystemExit(f"FATAL: {len(conflict)} accessions map to >1 patient_id across sources")
    return dict(zip(m["accession_number"], m["patient_id"]))


def training_ids(csvs, modality, pmap):
    """Accessions + patients of a training set. A CSV's own patient_id column is used
    as well as the global map; a disagreement between the two is fatal."""
    accs, own = set(), {}
    for c in csvs:
        df = read_csv_ids(c, modality)
        accs |= set(df["accession_number"])
        if "patient_id" in df.columns:
            own.update({a: p for a, p in zip(df["accession_number"], df["patient_id"]) if p})
    clash = [a for a, p in own.items() if a in pmap and pmap[a] != p]
    if clash:
        raise SystemExit(f"FATAL: {len(clash)} training accessions disagree with the patient map ({csvs})")
    lookup = {**pmap, **own}
    pids = {lookup[a] for a in accs if a in lookup}
    unmapped = {a for a in accs if a not in lookup}
    return accs, pids, unmapped


# ---------- chain from checkpoints (audit mode) ----------

_ckpt_cache = {}


def ckpt_meta(path):
    """(data_csvs, warm_start) for a checkpoint; data from saved args or KNOWN_TRAINING_DATA."""
    if path in _ckpt_cache:
        return _ckpt_cache[path]
    if path in KNOWN_TRAINING_DATA:
        meta = (KNOWN_TRAINING_DATA[path], None, "registry")
    else:
        import torch
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except TypeError:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        args = ck.get("args") if isinstance(ck, dict) else None
        if not args:
            raise SystemExit(f"FATAL: {path} has no saved args and is not in KNOWN_TRAINING_DATA; "
                             "lineage unknown -> cannot certify")
        d = args.get("data_dir") or V21_DATA_DIR
        mod = args.get("modality", "both")
        meta = ([f"{d}/train.csv", f"{d}/val.csv"], args.get("warm_start") or None,
                f"saved args (modality={mod})")
        del ck
    _ckpt_cache[path] = meta
    return meta


def chain_from_ckpt(path, k):
    """Fold checkpoint -> list of init entries (excluding the fold run itself)."""
    csvs, warm, src = ckpt_meta(path)
    fold_dir = FOLD_DIR.format(k=k)
    if not all(c.startswith(fold_dir + "/") for c in csvs):
        print(f"  WARNING fold {k}: checkpoint data_dir {os.path.dirname(csvs[0])} != {fold_dir}")
    chain, seen = [], {path}
    while warm:
        if warm in EXTERNAL_PRETRAINED:
            chain.append({"name": warm, "external": True})
            break
        if warm in seen:
            raise SystemExit(f"FATAL: warm-start cycle at {warm}")
        seen.add(warm)
        if not os.path.exists(warm) and warm not in KNOWN_TRAINING_DATA:
            # train_mil_v21.warm_start() silently trains from DINOv3 when the file is missing
            chain.append({"name": f"{warm} (missing on disk -> DINOv3 only)", "external": True})
            break
        csvs_w, warm_next, src_w = ckpt_meta(warm)
        chain.append({"name": os.path.relpath(warm, SYN), "checkpoint": warm,
                      "train_csvs": csvs_w, "source": src_w})
        warm = warm_next
    return chain


# ---------- main check ----------

def check_fold(k, chain, pmap, unmapped_policy):
    d = FOLD_DIR.format(k=k)
    test = read_csv_ids(f"{d}/test.csv")
    t_acc = set(test["accession_number"])
    t_pid = set(test.loc[test["patient_id"] != "", "patient_id"])
    t_mr = set(test.loc[test["modality"].str.lower() == "mr", "accession_number"])
    t_ct = set(test.loc[test["modality"].str.lower() == "ct", "accession_number"])
    no_pid = int((test["patient_id"] == "").sum())
    rows, ok = [], True
    if no_pid:
        ok = False
        print(f"  FAIL fold {k}: {no_pid} test studies without patient_id")

    own = {"name": f"fold_{k} own Stage-1 train+val",
           "train_csvs": [f"{d}/train.csv", f"{d}/val.csv"]}
    for entry in [own] + list(chain):
        name = entry["name"].format(k=k)
        if entry.get("external"):
            rows.append({"fold": k, "init": name, "external": True, "pass": True})
            print(f"  fold {k} | {name:<55} external pretrained, no patient data -> PASS")
            continue
        csvs = [c.format(k=k) for c in entry["train_csvs"]]
        accs, pids, unmapped = training_ids(csvs, entry.get("modality"), pmap)
        a_ov, p_ov = t_acc & accs, t_pid & pids
        # test studies whose PATIENT was seen (superset of accession overlap)
        seen_pat = set(test.loc[test["patient_id"].isin(pids), "accession_number"])
        unm_fail = bool(unmapped) and unmapped_policy == "fail"
        passed = not a_ov and not p_ov and not unm_fail
        ok &= passed
        r = {"fold": k, "init": name, "train_csvs": csvs, "n_train_studies": len(accs),
             "n_train_patients": len(pids), "n_unmapped_train_studies": len(unmapped),
             "n_test_studies": len(t_acc), "n_test_patients": len(t_pid),
             "accession_overlap": len(a_ov), "patient_overlap": len(p_ov),
             "test_studies_with_seen_patient": len(seen_pat),
             "test_mr_studies_seen_accession": len(t_mr & a_ov), "n_test_mr": len(t_mr),
             "test_ct_studies_seen_accession": len(t_ct & a_ov), "n_test_ct": len(t_ct),
             "pass": passed}
        rows.append(r)
        pct_mr = 100 * r["test_mr_studies_seen_accession"] / max(1, len(t_mr))
        print(f"  fold {k} | {name:<55} train {len(accs):>5} studies / {len(pids):>5} pts"
              f" | overlap acc {len(a_ov):>5} pts {len(p_ov):>5} (test studies of seen pts {len(seen_pat)})"
              f" | MR test seen {r['test_mr_studies_seen_accession']}/{len(t_mr)} ({pct_mr:.1f}%)"
              f" CT {r['test_ct_studies_seen_accession']}/{len(t_ct)}"
              f" | unmapped {len(unmapped)} -> {'PASS' if passed else 'FAIL'}")
    return ok, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", help="JSON with folds + init_chain (pre-flight)")
    ap.add_argument("--audit-ckpts", help="fold checkpoint path pattern with {k} (post-hoc)")
    ap.add_argument("--folds", help="comma list; overrides the spec (default: spec folds, else 0-4)")
    ap.add_argument("--unmapped", choices=["fail", "warn"], default="fail",
                    help="training studies without a patient_id (cannot rule out patient overlap)")
    ap.add_argument("--out", help="write a JSON report here (not next to the data)")
    a = ap.parse_args()
    if not a.spec and not a.audit_ckpts:
        ap.error("give --spec and/or --audit-ckpts")

    spec = json.load(open(a.spec)) if a.spec else {}
    folds = ([int(x) for x in a.folds.split(",")] if a.folds
             else spec.get("folds") or [0, 1, 2, 3, 4])
    pmap = build_patient_map(folds)
    print(f"patient map: {len(pmap)} accessions -> {len(set(pmap.values()))} patients")

    report, all_ok = {"spec": a.spec, "audit_ckpts": a.audit_ckpts, "folds": []}, True
    for k in folds:
        chain = list(spec.get("init_chain", []))
        if a.audit_ckpts:
            p = a.audit_ckpts.format(k=k)
            print(f"[fold {k}] audit {p}")
            chain += chain_from_ckpt(p, k)
        else:
            print(f"[fold {k}] spec {spec.get('name', a.spec)}")
        ok, rows = check_fold(k, chain, pmap, a.unmapped)
        all_ok &= ok
        report["folds"].extend(rows)

    report["pass"] = bool(all_ok)
    print("\nRESULT:", "PASS - no outer test fold is exposed through any init checkpoint"
          if all_ok else "FAIL - at least one outer test fold overlaps an init checkpoint's training data")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=2)
        print("WROTE ->", a.out)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
