"""reader_thresholds.py (16 Nov 2026): operating thresholds for the five fully nested outer Stage-1 models and the
binary calls for the 171 reader-study cases. CPU only, READ-ONLY on all inputs, refuses to overwrite.

Rule (16 Nov 2026, fixed before any reader result): for outer model k and each finding, the threshold maximizes
the Youden index on that model's own early-stopping patients (data_clean_cd_cv5/fold_k/val.csv), labels = the
report-derived training labels. Convention copied from production (heldout_full/prod_seeds_eval.py, A12 / R4.m2;
revision_extra/cpu_extra2.py A25): per finding and per modality (MR, CT), confirmed-CD rows of the validation split
(population "CD", the one reported and frozen in the CrohnSight bundle; "all" also computed), restricted diffusion on
MR only, `fpr, tpr, th = roc_curve(y, p); cut = th[argmax(tpr - fpr)]` (ties -> the first maximum = the highest
threshold), call = p >= cut. A modality-pooled threshold is also computed for reference only; it is not used.

Calls are made on the STORED test-fold predictions (predictions/nested_full_img/outer_k/outer_{mr,ct}.csv, = the
13 Nov Excel). The same-hardware re-run of the reader cases is used only to check reproduction and flag calls that
would change. No comparison with radiologist reads is made here.

  python reader_thresholds.py <reader_cases_171.csv> [--rt DIR]
Writes <RT>/reader_thresholds.json (no accession numbers) and <RT>/reader_calls.csv.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
from stage2_common import LAB10  # noqa: E402  (same label list and order as every Stage-2 / A25 script)

SYN = "/path/to/data/Phase9_V21"
CV5 = f"{SYN}/data_clean_cd_cv5"
PRED = f"{SYN}/predictions/nested_full_img"
ap = argparse.ArgumentParser()
ap.add_argument("reader_csv")
ap.add_argument("--rt", default=f"{SYN}/revision_extra/reader_thresholds")
ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args()
OUT_J, OUT_C = f"{a.rt}/reader_thresholds.json", f"{a.rt}/reader_calls.csv"
for p in (OUT_J, OUT_C):
    if os.path.exists(p):
        sys.exit(f"REFUSE: {p} exists")
norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
pidn = lambda s: pd.to_numeric(s, errors="coerce").astype("Int64").astype(str)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
P10 = [f"pred_{l}" for l in LAB10]
LABS = {"mr": LAB10, "ct": [l for l in LAB10 if l != "ileum_dwi"], "pooled": [l for l in LAB10 if l != "ileum_dwi"]}
UNSTABLE_NPOS = 20


def youden(y, p):
    fpr, tpr, th = roc_curve(y, p)
    j = tpr - fpr
    i = int(np.argmax(j))
    fpr2, tpr2, th2 = roc_curve(y, p, drop_intermediate=False)          # same cut without point dropping
    assert float(th2[int(np.argmax(tpr2 - fpr2))]) == float(th[i])
    return float(th[i]), float(j[i]), int((np.abs(j - j[i]) < 1e-12).sum())


def block(d, l, rng_seed=42):
    y, p = d[l].astype(int).to_numpy(), d[f"pred_{l}"].to_numpy()
    npos, nneg = int(y.sum()), int(len(y) - y.sum())
    if npos == 0 or nneg == 0:
        return {"assessable": False, "n_pos": npos, "n_neg": nneg}
    cut, J, ties = youden(y, p)
    assert np.isfinite(cut), "Youden maximum at the infinite threshold (J = 0 everywhere)"
    yh = p >= cut
    sens, spec = float((yh & (y == 1)).sum() / npos), float((~yh & (y == 0)).sum() / nneg)
    assert abs((sens + spec - 1) - J) < 1e-9
    # spread of the threshold under a patient-clustered bootstrap of the validation rows (stability only)
    g = d.pid.to_numpy(); u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}
    rng = np.random.RandomState(rng_seed); bc = []
    for _ in range(a.n_boot):
        kk = np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)])
        if 0 < y[kk].sum() < len(kk):
            bc.append(youden(y[kk], p[kk])[0])
    bc = np.array([c for c in bc if np.isfinite(c)])
    return {"assessable": True, "threshold": cut, "youden_j": J, "sens_val": sens, "spec_val": spec,
            "auc_val": float(roc_auc_score(y, p)), "n_pos": npos, "n_neg": nneg, "n_patients": int(len(u)),
            "n_tied_maxima": ties, "boot_threshold_p2.5_p50_p97.5": [float(np.percentile(bc, q)) for q in (2.5, 50, 97.5)],
            "n_boot_used": int(len(bc)), "unstable_few_pos": npos < UNSTABLE_NPOS}


# ---------------------------------------------------------------- reader cases
R = pd.read_csv(a.reader_csv, dtype={"acc": str})
R["acc"] = norm(R.acc); R["mod"] = R.modality.map({"MRE": "mr", "CTE": "ct"})
assert R.acc.is_unique and len(R) == 171 and R["mod"].value_counts().to_dict() == {"mr": 111, "ct": 60}

res = {"rule": "Youden index (sensitivity + specificity - 1) on each outer model's own early-stopping split "
               "(data_clean_cd_cv5/fold_k/val.csv), per finding and per modality; fixed 16 Nov 2026",
       "convention": "as production A12/A25 (heldout_full/prod_seeds_eval.py, revision_extra/cpu_extra2.py): "
                     "sklearn roc_curve, cut = thresholds[argmax(tpr - fpr)] (ties -> highest threshold), call = p >= cut; "
                     "primary population = confirmed CD rows of val ('CD'), 'all' = every val row; restricted diffusion MR only; "
                     "'pooled' (MR + CT together) for reference only, not used for calls",
       "labels": "report-derived training labels in data_clean_cd_cv5 (same as model training)",
       "sklearn": sklearn.__version__, "unstable_flag": f"n_pos < {UNSTABLE_NPOS} in the population x modality",
       "checks": {}, "per_model": {}, "inputs_md5": {}}
calls, repro_diff = [], {}
for k in range(5):
    sp = {s: pd.read_csv(f"{CV5}/fold_{k}/{s}.csv", low_memory=False) for s in ("train", "val", "test")}
    for s in sp.values():
        s["acc"] = norm(s.accession_number); s["pid"] = pidn(s.patient_id); s["mod"] = s.modality.str.lower()
        assert s.acc.is_unique and (s.pid != "<NA>").all()
    tr, va, te = sp["train"], sp["val"], sp["test"]
    # 1. split integrity: test = fold k, train + val = the other folds, patient-level disjoint
    assert (te.fold == k).all() and set(tr.fold) | set(va.fold) == set(range(5)) - {k} and k not in set(va.fold)
    for (n1, d1), (n2, d2) in (("train", tr), ("val", va)), (("train", tr), ("test", te)), (("val", va), ("test", te)):
        assert not (set(d1.acc) & set(d2.acc)), f"k={k}: exam overlap {n1}/{n2}"
        assert not (set(d1.pid) & set(d2.pid)), f"k={k}: patient overlap {n1}/{n2}"
    # 2. reader cases of model k: in its test fold, not in its train or val (exam or patient)
    rk = R[R.outer_fold == k]
    assert set(rk.acc) <= set(te.acc)
    rpid = set(te.set_index("acc").loc[list(rk.acc), "pid"])
    assert not (set(rk.acc) & (set(tr.acc) | set(va.acc))) and not (rpid & (set(tr.pid) | set(va.pid)))
    n_other_val = int(R.acc.isin(va.acc).sum())       # reader cases of OTHER models that sit in this val (allowed)
    assert not R[R.acc.isin(va.acc)].outer_fold.eq(k).any()
    res["checks"][k] = {"n_train": len(tr), "n_val": len(va), "n_test": len(te),
                        "val_patients": int(va.pid.nunique()), "val_folds": sorted(int(x) for x in va.fold.unique()),
                        "overlap_train_val_test_exam_patient": 0, "reader_cases": int(len(rk)),
                        "reader_cases_or_patients_in_own_train_or_val": 0,
                        "reader_cases_of_other_models_in_this_val": n_other_val}
    # 3. new val predictions: exactly the val rows, right modality, probabilities
    pv = []
    for m in ("mr", "ct"):
        f = f"{a.rt}/preds/outer_{k}_val_{m}.csv"; res["inputs_md5"][os.path.basename(f)] = md5(f)
        x = pd.read_csv(f); x["acc"] = norm(x.accession_number)
        assert (x.modality == m).all() and len(x) == int((va["mod"] == m).sum()), (k, m, len(x))
        pv.append(x)
    pv = pd.concat(pv, ignore_index=True)
    assert pv.acc.is_unique and set(pv.acc) == set(va.acc)
    assert pv[P10].notna().all().all() and ((pv[P10] >= 0) & (pv[P10] <= 1)).all().all()
    v = va.merge(pv[["acc"] + P10], on="acc", validate="one_to_one")
    assert len(v) == len(va)
    # 4. thresholds
    T = {}
    for pop in ("CD", "all"):
        vp = v[v.IBD_subtype.astype(str).str.upper() == "CD"] if pop == "CD" else v
        T[pop] = {}
        for m in ("mr", "ct", "pooled"):
            vm = vp if m == "pooled" else vp[vp["mod"] == m]
            T[pop][m] = {"n": int(len(vm)), **{l: block(vm, l) for l in LABS[m]}}
    res["per_model"][k] = T
    # 5. stored test predictions of the reader cases (the predictions of record) + same-hardware reproduction
    st, rp = [], []
    for m in ("mr", "ct"):
        x = pd.read_csv(f"{PRED}/outer_{k}/outer_{m}.csv"); x["acc"] = norm(x.accession_number)
        st.append(x[x.acc.isin(rk.acc)])
        f = f"{a.rt}/preds/outer_{k}_reader_{m}.csv"; res["inputs_md5"][os.path.basename(f)] = md5(f)
        y = pd.read_csv(f); y["acc"] = norm(y.accession_number); rp.append(y)
    st, rp = pd.concat(st, ignore_index=True), pd.concat(rp, ignore_index=True)
    assert st.acc.is_unique and set(st.acc) == set(rk.acc) and rp.acc.is_unique and set(rp.acc) == set(rk.acc)
    c = rk.merge(st[["acc"] + P10], on="acc", validate="one_to_one").merge(
        rp[["acc"] + P10].rename(columns={p: p + "_rerun" for p in P10}), on="acc", validate="one_to_one")
    for l in LAB10:
        ok = c[f"xlsx_{l}"].notna()
        assert (np.abs(c.loc[ok, f"pred_{l}"] - c.loc[ok, f"xlsx_{l}"]) <= 5e-5 + 1e-9).all(), f"Excel mismatch {l}"
    diffs = [np.abs(c[f"pred_{l}"] - c[f"pred_{l}_rerun"])[(c["mod"] == "mr") | (l != "ileum_dwi")] for l in LAB10]
    repro_diff[k] = float(max(d.max() for d in diffs))
    c["outer_fold"] = k
    calls.append((c, T))

# ---------------------------------------------------------------- calls
rows = []
n_flip_rerun, n_diff_all, near, not_assessable = 0, 0, [], set()
for c, T in calls:
    for _, r in c.iterrows():
        o = {"acc": r.acc, "modality": r.modality, "outer_fold": int(r.outer_fold)}
        for l in LAB10:
            if r["mod"] == "ct" and l == "ileum_dwi":
                o[f"call_{l}"] = pd.NA; continue
            b, ball = T["CD"][r["mod"]][l], T["all"][r["mod"]][l]
            if not b["assessable"]:                       # no positives or no negatives in val: no threshold
                o[f"call_{l}"] = pd.NA; not_assessable.add((int(r.outer_fold), r["mod"], l)); continue
            cut = b["threshold"]
            o[f"call_{l}"] = int(r[f"pred_{l}"] >= cut)
            n_flip_rerun += int((r[f"pred_{l}_rerun"] >= cut) != (r[f"pred_{l}"] >= cut))
            n_diff_all += int((r[f"pred_{l}"] >= ball["threshold"]) != (r[f"pred_{l}"] >= cut))
            near.append(abs(r[f"pred_{l}"] - cut))
        rows.append(o)
out = pd.DataFrame(rows)
cc = [f"call_{l}" for l in LAB10]
assert len(out) == 171 and out.modality.value_counts().to_dict() == {"MRE": 111, "CTE": 60}
assert out.loc[out.modality == "CTE", "call_ileum_dwi"].isna().all()
assert not_assessable or out.loc[out.modality == "MRE", cc].notna().all().all()
res["calls"] = {"n_cases": 171, "by_modality": {"MRE": 111, "CTE": 60},
                "by_model": {int(i): int(n) for i, n in out.outer_fold.value_counts().sort_index().items()},
                "not_assessable_model_modality_finding": sorted(map(list, not_assessable)),
                "n_calls": int(out[cc].notna().sum().sum()),
                "positive_calls_per_finding": {l: {m: int(out.loc[out.modality == m, f"call_{l}"].dropna().astype(int).sum())
                                                   for m in ("MRE", "CTE")} for l in LAB10},
                "rerun_max_abs_diff_per_model": repro_diff,
                "calls_changed_if_rerun_predictions_were_used": n_flip_rerun,
                "calls_changed_if_population_all_thresholds_were_used": n_diff_all,
                "min_abs_distance_pred_to_threshold": float(min(near)),
                "source_predictions": "predictions/nested_full_img/outer_k/outer_{mr,ct}.csv (stored; = 13 Nov Excel to 4 dp)"}
with open(OUT_J, "x") as f:
    json.dump(res, f, indent=1, default=lambda x: int(x) if isinstance(x, np.integer) else str(x))
with open(OUT_C, "x") as f:
    out.to_csv(f, index=False)
print("WROTE", OUT_J, OUT_C)
for k in range(5):
    print(f"outer {k}: " + " | ".join(f"{m} " + " ".join(f"{l[6:12] if l.startswith('ileum') else 'colon'}={res['per_model'][k]['CD'][m][l].get('threshold', float('nan')):.3f}"
                                                       f"({res['per_model'][k]['CD'][m][l]['n_pos']})"
                                                       for l in LABS[m]) for m in ("mr", "ct")))
print(json.dumps(res["calls"], indent=1, default=str))
