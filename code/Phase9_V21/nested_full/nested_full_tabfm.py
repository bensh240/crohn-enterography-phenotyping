"""nested_full_tabfm.py - TabFM head (discrete-time method) on the FULLY nested
Stage-2 design: per outer fold k, fit on the inner cross-fitted features of folds != k, score fold k with the outer
model's features. Surgery only. Feature sets: combined9 (primary) and combined10.
Method unchanged: horizons (1, 2, 3, 5, 7) y, censoring-aware per-horizon labels, event-stratified context cap 768
(positives capped at 192), 16 estimators, seed 42 + fold (+ horizon index), risk = mean of horizon probabilities.
Paired delta vs the nested Cox on the same rows (needs nested_full_stage2.py's OOF CSV).

conda env tabfm, pinned to argus01 (TabFM hangs on argus03 GPUs):
  CROHN_OUTCOMES_VERSION=v3 python nested_full/nested_full_tabfm.py
Writes clean_cd/v3_outcomes[/cohort]/nested_full_img_tabfm.json (refuses to overwrite).
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_common import (OUT_DIR, COHORT, OUTCOMES_VERSION, PRED_ROOT, oof_csv, P10, P9, C, load_surv, design,  # noqa: E402
                           outcome_arrays, nested_designs, summarize, paired_delta)

warnings.filterwarnings("ignore")
OUT = f"{OUT_DIR}/nested_full_img_tabfm.json"
if os.path.exists(OUT) and os.environ.get("NFULL_OVERWRITE") != "1":
    sys.exit(f"REFUSE: {OUT} exists")

import torch  # noqa: E402
from tabfm import TabFMClassifier  # noqa: E402
from tabfm.src.pytorch import tabfm_v1_0_0 as tv  # noqa: E402

HORIZONS = (1.0, 2.0, 3.0, 5.0, 7.0)
MAXCTX, NEST = 768, 16
DEV = "cuda" if torch.cuda.is_available() else "cpu"
net = tv.load("classification", device=DEV, dtype=(torch.bfloat16 if DEV == "cuda" else torch.float32))
print(f"TabFM on {DEV}", flush=True)


def subsample(X, ev, maxn, seed):
    n = len(X)
    if n <= maxn: return X, ev
    rng = np.random.default_rng(seed)
    pos, neg = np.where(ev == 1)[0], np.where(ev == 0)[0]
    n_pos = min(len(pos), max(maxn // 4, 1)); n_neg = maxn - n_pos
    if n_neg > len(neg): n_neg = len(neg); n_pos = min(len(pos), maxn - n_neg)
    idx = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
    rng.shuffle(idx)
    return X[idx], ev[idx]


def horizon_risk(Xtr, etr, ttr, Xte, seed):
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


raw = load_surv().reset_index(drop=True)
designs = nested_designs(raw)
o = "surgery"
e_all, t_all = outcome_arrays(raw, o)
ok = np.isfinite(t_all) & (t_all > 0)
e, t = e_all[ok], t_all[ok]
sub = raw.loc[ok]
pid = sub.patient_id.astype(str).to_numpy(); mod = sub.modality.to_numpy(); fold = sub["fold"].astype(int).to_numpy()
res = {"config": {"method": "discrete-time TabFM, fully nested features",
                  "horizons": list(HORIZONS), "max_context": MAXCTX, "n_estimators": NEST, "device": DEV,
                  "outcomes_version": OUTCOMES_VERSION, "cohort": COHORT, "outcome": o}}
risks = {}
for fs, cols in (("combined9", P9 + C), ("combined10", P10 + C)):
    r = pd.Series(np.nan, index=raw.index)
    for k, (tr, te) in designs.items():
        etr, ttr = outcome_arrays(tr, o); _, tte = outcome_arrays(te, o)
        oktr = np.isfinite(ttr) & (ttr > 0); okte = np.isfinite(tte) & (tte > 0)
        r.loc[te.index[okte]] = horizon_risk(design(tr, cols)[oktr], etr[oktr].astype(int), ttr[oktr],
                                                  design(te, cols)[okte], seed=42 + int(k))
        print(f"  {fs} outer fold {k} done", flush=True)
    risks[fs] = r[ok].to_numpy()
    res[fs] = summarize(e, t, risks[fs], pid, mod, fold)
    print(f"TabFM {fs}: {res[fs]['pooled']:.4f} {res[fs]['ci']} | MR {res[fs]['mr']['pooled']:.4f} "
          f"CT {res[fs]['ct']['pooled']:.4f}", flush=True)
    json.dump(res, open(OUT, "w"), indent=2)
cox = pd.read_csv(oof_csv())
assert (cox.accession_number.astype(str).to_numpy() == raw.accession_number.to_numpy()).all()
res["paired"] = {}
for fs in ("combined9", "combined10"):
    rc = cox[f"risk_{o}_{fs}"].to_numpy()[ok]
    res["paired"][f"tabfm_minus_cox_{fs}"] = {"all": paired_delta(e, t, risks[fs], rc, pid)}
    for m in ("mr", "ct"):
        s = mod == m
        res["paired"][f"tabfm_minus_cox_{fs}"][m] = paired_delta(e[s], t[s], risks[fs][s], rc[s], pid[s])
res["paired"]["tabfm_combined9_minus_combined10"] = {"all": paired_delta(e, t, risks["combined9"], risks["combined10"], pid)}
json.dump(res, open(OUT, "w"), indent=2)
print("WROTE ->", OUT)
