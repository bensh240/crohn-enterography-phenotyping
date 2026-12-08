"""heldout_tabfm.py - TabFM on the production hold-out (D8 seeds 42/43/44), the TabFM counterpart of prod_seeds_eval.py.

Per seed: features = that seed's Stage-1 predictions (images only, new recipe); TabFM (discrete-time method,
copied verbatim from nested_full/nested_full_tabfm.py: horizons 1/2/3/5/7 y, censoring-aware labels, context cap 768 with
positives capped at 192, 16 estimators, risk = mean of horizon probabilities) is fitted on the dev rows (train + val
split) and scored once on the test rows. The Cox reference is refitted here with the production recipe
(stage2_common.fit_predict) on the same rows, so the paired delta is on identical rows. Surgery only, as the nested run.
Feature sets: combined9 (primary) and combined10.

conda env tabfm, argus01 only (TabFM hangs on argus03 GPUs):
  CROHN_OUTCOMES_VERSION=v3 python revision_extra/heldout_tabfm.py [--seeds 42,43,44] [--out PATH]
Writes clean_cd/v3_outcomes/revx_heldout_tabfm.json (refuses to overwrite unless NFULL_OVERWRITE=1).
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

PH9 = "/path/to/code/Phase9_V21"
sys.path.insert(0, f"{PH9}/nested_full")
from stage2_common import (SYN, OUT_DIR, OUTCOMES_VERSION, P10, P9, C, load_surv, design, outcome_arrays,  # noqa: E402
                           fit_predict, cidx, boot_ci, paired_delta)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="42,43,44")
ap.add_argument("--out", default=f"{OUT_DIR}/revx_heldout_tabfm.json")
a = ap.parse_args()
SEEDS = [int(x) for x in a.seeds.split(",")]
if os.path.exists(a.out) and os.environ.get("NFULL_OVERWRITE") != "1":
    sys.exit(f"REFUSE: {a.out} exists")

import torch  # noqa: E402
from tabfm import TabFMClassifier  # noqa: E402
from tabfm.src.pytorch import tabfm_v1_0_0 as tv  # noqa: E402

HORIZONS = (1.0, 2.0, 3.0, 5.0, 7.0)
MAXCTX, NEST = 768, 16
DEV = "cuda" if torch.cuda.is_available() else "cpu"
net = tv.load("classification", device=DEV, dtype=(torch.bfloat16 if DEV == "cuda" else torch.float32))
print(f"TabFM on {DEV}", flush=True)


def subsample(X, ev, maxn, seed):      # verbatim from nested_full_tabfm.py
    n = len(X)
    if n <= maxn: return X, ev
    rng = np.random.default_rng(seed)
    pos, neg = np.where(ev == 1)[0], np.where(ev == 0)[0]
    n_pos = min(len(pos), max(maxn // 4, 1)); n_neg = maxn - n_pos
    if n_neg > len(neg): n_neg = len(neg); n_pos = min(len(pos), maxn - n_neg)
    idx = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
    rng.shuffle(idx)
    return X[idx], ev[idx]


def horizon_risk(Xtr, etr, ttr, Xte, seed):   # verbatim from nested_full_tabfm.py
    risks = []
    for hi, h in enumerate(HORIZONS):
        known = ((etr == 1) & (ttr <= h)) | (ttr >= h)
        yh = ((etr == 1) & (ttr <= h)).astype(int)
        if known.sum() < 30 or yh[known].sum() < 5: continue
        Xc, yc = subsample(Xtr[known], yh[known], MAXCTX, seed + hi)
        if len(np.unique(yc)) < 2: continue
        clf = TabFMClassifier(net, n_estimators=NEST)
        clf.fit(Xc, yc)
        probs = []
        for lo in range(0, len(Xte), 512):
            probs.append(clf.predict_proba(Xte[lo:lo+512])[:, 1])
        risks.append(np.concatenate(probs))
    return np.mean(np.stack(risks, 0), 0)


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


PRED = f"{SYN}/predictions/heldout_full_img/prod"
split = {s: pd.read_csv(f"{SYN}/data_clean_cd/{s}.csv", low_memory=False) for s in ("train", "val", "test")}
for s in split.values():
    s["accession_number"] = norm(s.accession_number)
raw = load_surv().reset_index(drop=True)
raw["accession_number"] = norm(raw.accession_number)
dev_acc = set(split["train"].accession_number) | set(split["val"].accession_number)
test_acc = set(split["test"].accession_number)
raw["part"] = np.where(raw.accession_number.isin(test_acc), "test", np.where(raw.accession_number.isin(dev_acc), "dev", "none"))
assert not (set(raw.loc[raw.part == "dev", "patient_id"].astype(str)) & set(raw.loc[raw.part == "test", "patient_id"].astype(str)))

o = "surgery"
res = {"config": {"method": "discrete-time TabFM, verbatim from nested_full_tabfm.py", "horizons": list(HORIZONS),
                  "max_context": MAXCTX, "n_estimators": NEST, "device": DEV, "outcome": o, "outcomes_version": OUTCOMES_VERSION,
                  "design": "Stage 1 = production seed (train split); TabFM and Cox fitted on dev rows (train+val), scored on test rows",
                  "tabfm_seed": "42 (+ horizon index), as fold 0 of the nested run"}, "per_seed": {}}
for sd in SEEDS:
    P = pd.concat([pd.read_csv(f"{PRED}/seed_{sd}_{s}_{m}.csv") for s in ("train", "val", "test") for m in ("mr", "ct")])
    P["accession_number"] = norm(P.accession_number)
    assert P.accession_number.is_unique
    d = raw[raw.part != "none"].merge(P[["accession_number"] + P10], on="accession_number", how="left", validate="one_to_one")
    assert not d[P10].isna().values.any()
    e, t = outcome_arrays(d, o); ok = np.isfinite(t) & (t > 0)
    dv, ts = ok & (d.part == "dev").to_numpy(), ok & (d.part == "test").to_numpy()
    g = d.patient_id.astype(str).to_numpy()[ts]; mod = d.modality.to_numpy()[ts]
    r = {"n_dev": int(dv.sum()), "events_dev": int(e[dv].sum()), "n_test": int(ts.sum()), "events_test": int(e[ts].sum())}
    for fs, cols in (("combined9", P9 + C), ("combined10", P10 + C)):
        X = design(d, cols)
        rt = horizon_risk(X[dv], e[dv].astype(int), t[dv], X[ts], seed=42)
        rc = fit_predict(X[dv], e[dv], t[dv], X[ts])[0]
        r[fs] = {"tabfm": {"c": cidx(e[ts], t[ts], rt), "ci": boot_ci(e[ts], t[ts], rt, g),
                           "mr": cidx(e[ts][mod == "mr"], t[ts][mod == "mr"], rt[mod == "mr"]),
                           "ct": cidx(e[ts][mod == "ct"], t[ts][mod == "ct"], rt[mod == "ct"])},
                 "cox": {"c": cidx(e[ts], t[ts], rc), "ci": boot_ci(e[ts], t[ts], rc, g)},
                 "paired_tabfm_minus_cox": paired_delta(e[ts], t[ts], rt, rc, g)}
        print(f"seed {sd} {fs}: TabFM {r[fs]['tabfm']['c']:.4f} {np.round(r[fs]['tabfm']['ci'], 3).tolist()} | Cox {r[fs]['cox']['c']:.4f} "
              f"| delta {r[fs]['paired_tabfm_minus_cox']['delta']:+.4f} {np.round(r[fs]['paired_tabfm_minus_cox']['ci'], 3).tolist()}", flush=True)
    res["per_seed"][sd] = r
    json.dump(res, open(a.out, "w"), indent=2)


def spread(v):
    return {"values": v, "mean": float(np.mean(v))} if len(v) < 2 else \
        {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "min": float(min(v)), "max": float(max(v))}


res["across_seeds"] = {}
for fs in ("combined9", "combined10"):
    res["across_seeds"][f"tabfm_{fs}"] = spread([res["per_seed"][s][fs]["tabfm"]["c"] for s in SEEDS])
    res["across_seeds"][f"cox_{fs}"] = spread([res["per_seed"][s][fs]["cox"]["c"] for s in SEEDS])
    res["across_seeds"][f"delta_{fs}"] = spread([res["per_seed"][s][fs]["paired_tabfm_minus_cox"]["delta"] for s in SEEDS])
json.dump(res, open(a.out, "w"), indent=2)
print("WROTE ->", a.out)
