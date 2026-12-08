"""prod_seeds_eval.py - D8: production-split Stage 1 in the new recipe (images only, DINOv3 only, CT DWI masked),
3 seeds (42, 43, 44). Per seed:
  Stage 1: detection on the production TEST split (653 studies; CD-only 482 as in the paper): macro-AUC MR (10) / CT (9),
           per-label AUC, patient-clustered CI; Youden thresholds chosen on the VAL split (A12, R4.m2) and applied to
           test (sensitivity, specificity, PPV, NPV).
  Stage 2: Cox (production recipe) fit on the dev rows (train + val split) and evaluated on the test rows only.
           The dev features are in-sample for Stage 1 (Stage 1 trained on them) -> the Cox is fit on optimistic
           features; the test rows are unseen by both stages, so the test C is a valid hold-out estimate.
Across seeds: mean, SD, min, max of every metric.

  CROHN_OUTCOMES_VERSION=v3 python heldout_full/prod_seeds_eval.py      (Argus01, CPU)
Writes clean_cd/v3_outcomes/heldout_full_prod_seeds.json (refuses to overwrite unless NFULL_OVERWRITE=1).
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
from stage2_common import (SYN, OUT_DIR, OUTCOMES_VERSION, LAB10, P10, P9, C, OUTCOMES, load_surv, design,  # noqa: E402
                           outcome_arrays, fit_predict, cidx, boot_ci)

warnings.filterwarnings("ignore")
SEEDS = (42, 43, 44)
PRED = os.environ.get("HFULL_PRED_ROOT", f"{SYN}/predictions/heldout_full_img") + "/prod"
OUT = f"{OUT_DIR}/heldout_full_prod_seeds.json"
if os.environ.get("HFULL_PRED_ROOT"):
    OUT = f"{os.environ['HFULL_PRED_ROOT']}/TEST_prod_seeds.json"
if os.path.exists(OUT) and os.environ.get("NFULL_OVERWRITE") != "1":
    sys.exit(f"REFUSE: {OUT} exists")


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


split = {s: pd.read_csv(f"{SYN}/data_clean_cd/{s}.csv", low_memory=False) for s in ("train", "val", "test")}
for s in split.values():
    s["accession_number"] = norm(s.accession_number)
raw = load_surv().reset_index(drop=True)
raw["accession_number"] = norm(raw.accession_number)
dev_acc = set(split["train"].accession_number) | set(split["val"].accession_number)
test_acc = set(split["test"].accession_number)
raw["part"] = np.where(raw.accession_number.isin(test_acc), "test", np.where(raw.accession_number.isin(dev_acc), "dev", "none"))
assert not (set(raw.loc[raw.part == "dev", "patient_id"].astype(str)) & set(raw.loc[raw.part == "test", "patient_id"].astype(str)))


def macro_ci(df, labs, n=1000, seed=42):
    g = df.patient_id.astype(str).to_numpy(); u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}
    rng = np.random.RandomState(seed); v = []
    for _ in range(n):
        s = df.iloc[np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)])]
        a = [roc_auc_score(s[l].astype(int), s[f"pred_{l}"]) for l in labs if s[l].nunique() > 1]
        v.append(np.mean(a))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


res = {"config": {"seeds": list(SEEDS), "outcomes_version": OUTCOMES_VERSION,
                  "stage2": "Cox fit on dev rows (train+val split, in-sample Stage-1 features), evaluated on test rows",
                  "thresholds": "Youden on the val split, applied to test"}, "per_seed": {}}
for sd in SEEDS:
    P = {s: pd.concat([pd.read_csv(f"{PRED}/seed_{sd}_{s}_{m}.csv") for m in ("mr", "ct")]) for s in ("train", "val", "test")}
    for v in P.values():
        v["accession_number"] = norm(v.accession_number)
    r = {"detection": {}, "stage2": {}}
    for pop in ("all", "CD"):
        r["detection"][pop] = {}
        te = split["test"].merge(P["test"][["accession_number"] + P10], on="accession_number", validate="one_to_one")
        va = split["val"].merge(P["val"][["accession_number"] + P10], on="accession_number", validate="one_to_one")
        if pop == "CD":
            te, va = te[te.IBD_subtype.astype(str).str.upper() == "CD"], va[va.IBD_subtype.astype(str).str.upper() == "CD"]
        for mod in ("mr", "ct"):
            tm, vm = te[te.modality == mod], va[va.modality == mod]
            labs = [l for l in LAB10 if not (mod == "ct" and l == "ileum_dwi")]
            per, thr = {}, {}
            for l in labs:
                if tm[l].nunique() < 2 or vm[l].nunique() < 2:
                    continue
                fpr, tpr, th = roc_curve(vm[l].astype(int), vm[f"pred_{l}"])
                cut = float(th[np.argmax(tpr - fpr)])
                y, p = tm[l].astype(int).to_numpy(), (tm[f"pred_{l}"] >= cut).to_numpy()
                tp, fn, tn, fp = int((p & (y == 1)).sum()), int((~p & (y == 1)).sum()), int((~p & (y == 0)).sum()), int((p & (y == 0)).sum())
                per[l] = {"auc": float(roc_auc_score(y, tm[f"pred_{l}"])), "threshold_val": cut, "n_pos": int(y.sum()),
                          "sens": tp / max(1, tp + fn), "spec": tn / max(1, tn + fp),
                          "ppv": tp / max(1, tp + fp), "npv": tn / max(1, tn + fn)}
            r["detection"][pop][mod] = {"n": int(len(tm)), "macro_auc": float(np.mean([x["auc"] for x in per.values()])),
                                        "ci": macro_ci(tm, list(per)), "per_label": per}
    feats = pd.concat([P["train"], P["val"]])[["accession_number"] + P10]
    dev = raw[raw.part == "dev"].merge(feats, on="accession_number", how="left", validate="one_to_one")
    tst = raw[raw.part == "test"].merge(P["test"][["accession_number"] + P10], on="accession_number", how="left", validate="one_to_one")
    assert not dev[P10].isna().values.any() and not tst[P10].isna().values.any()
    for o in OUTCOMES:
        ed, td = outcome_arrays(dev, o); et, tt = outcome_arrays(tst, o)
        okd, okt = np.isfinite(td) & (td > 0), np.isfinite(tt) & (tt > 0)
        e, t = et[okt], tt[okt]; pid = tst.patient_id.astype(str).to_numpy()[okt]; mod = tst.modality.to_numpy()[okt]
        r["stage2"][o] = {"n_test": int(okt.sum()), "events_test": int(e.sum())}
        for fs, cols in (("combined9", P9 + C), ("imaging9", P9), ("clinical", C), ("combined10", P10 + C)):
            rk = fit_predict(design(dev, cols)[okd], ed[okd], td[okd], design(tst, cols)[okt])[0]
            r["stage2"][o][fs] = {"pooled": cidx(e, t, rk), "ci": boot_ci(e, t, rk, pid),
                                  "mr": cidx(e[mod == "mr"], t[mod == "mr"], rk[mod == "mr"]),
                                  "ct": cidx(e[mod == "ct"], t[mod == "ct"], rk[mod == "ct"])}
    res["per_seed"][sd] = r
    print(f"seed {sd}: det CD MR {r['detection']['CD']['mr']['macro_auc']:.4f} CT {r['detection']['CD']['ct']['macro_auc']:.4f} | "
          f"surgery test C combined9 {r['stage2']['surgery']['combined9']['pooled']:.4f}", flush=True)


def spread(get):
    v = [get(res["per_seed"][s]) for s in SEEDS]
    return {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "min": float(min(v)), "max": float(max(v))}


res["across_seeds"] = {f"det_{pop}_{m}": spread(lambda r, p=pop, m=m: r["detection"][p][m]["macro_auc"])
                       for pop in ("all", "CD") for m in ("mr", "ct")}
for o in OUTCOMES:
    for fs in ("combined9", "imaging9", "clinical", "combined10"):
        res["across_seeds"][f"{o}_{fs}"] = spread(lambda r, o=o, fs=fs: r["stage2"][o][fs]["pooled"])
json.dump(res, open(OUT, "w"), indent=2)
print("WROTE ->", OUT)
