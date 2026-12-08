"""heldout_rsf.py - random survival forest on the production hold-out (D8 seeds 42/43/44): the conventional
non-linear comparator (R4.12) in the held-out design, next to heldout_tabfm.py and prod_seeds_eval.py.

Per seed: features = that seed's Stage-1 predictions; RSF (300 trees, grid min_samples_leaf {20, 50, 100} x
max_features {sqrt, 0.33}, as cpu_analyses.py A18) tuned by C over the 5 patient-level folds of the dev rows
(train + val split), refitted on all dev rows with the best setting, scored once on the test rows. Cox reference
refitted with the production recipe on the same rows; paired delta. Outcomes: surgery, steroid, biologic.
Feature set combined9 (primary).

  CROHN_OUTCOMES_VERSION=v3 python revision_extra/heldout_rsf.py [--seeds 42,43,44] [--out PATH]   (CPU)
Writes clean_cd/v3_outcomes/revx_heldout_rsf.json (refuses to overwrite unless NFULL_OVERWRITE=1).
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

PH9 = "/path/to/code/Phase9_V21"
sys.path.insert(0, f"{PH9}/nested_full")
from stage2_common import (SYN, OUT_DIR, OUTCOMES_VERSION, P10, P9, C, OUTCOMES, load_surv, design, outcome_arrays,  # noqa: E402
                           fit_predict, cidx, boot_ci, paired_delta)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="42,43,44")
ap.add_argument("--out", default=f"{OUT_DIR}/revx_heldout_rsf.json")
a = ap.parse_args()
SEEDS = [int(x) for x in a.seeds.split(",")]
if os.path.exists(a.out) and os.environ.get("NFULL_OVERWRITE") != "1":
    sys.exit(f"REFUSE: {a.out} exists")
GRID = [dict(min_samples_leaf=l, max_features=f) for l in (20, 50, 100) for f in ("sqrt", 0.33)]
NJ = int(os.environ.get("OMP_NUM_THREADS", "8"))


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

res = {"config": {"model": "RandomSurvivalForest, 300 trees, random_state 42", "grid": GRID,
                  "tuning": "C over the 5 patient-level folds of the dev rows", "features": "combined9 (P9 + 13 clinical)",
                  "outcomes_version": OUTCOMES_VERSION}, "per_seed": {}}
for sd in SEEDS:
    P = pd.concat([pd.read_csv(f"{PRED}/seed_{sd}_{s}_{m}.csv") for s in ("train", "val", "test") for m in ("mr", "ct")])
    P["accession_number"] = norm(P.accession_number)
    assert P.accession_number.is_unique
    d = raw[raw.part != "none"].merge(P[["accession_number"] + P10], on="accession_number", how="left", validate="one_to_one")
    assert not d[P10].isna().values.any()
    X = design(d, P9 + C)
    r = {}
    for o in OUTCOMES:
        e, t = outcome_arrays(d, o); ok = np.isfinite(t) & (t > 0)
        dv, ts = ok & (d.part == "dev").to_numpy(), ok & (d.part == "test").to_numpy()
        fdev = d["fold"].astype(int).to_numpy()[dv]
        Xd, ed, td = X[dv], e[dv], t[dv]
        scores = []
        for gp in GRID:
            cs = []
            for i in sorted(set(fdev)):
                tr_, va_ = fdev != i, fdev == i
                m = RandomSurvivalForest(n_estimators=300, random_state=42, n_jobs=NJ, **gp).fit(Xd[tr_], Surv.from_arrays(ed[tr_], td[tr_]))
                cs.append(cidx(ed[va_], td[va_], m.predict(Xd[va_])))
            scores.append(float(np.mean(cs)))
        best = GRID[int(np.argmax(scores))]
        rf = RandomSurvivalForest(n_estimators=300, random_state=42, n_jobs=NJ, **best).fit(Xd, Surv.from_arrays(ed, td))
        rr = rf.predict(X[ts])
        rc = fit_predict(Xd, ed, td, X[ts])[0]
        g = d.patient_id.astype(str).to_numpy()[ts]
        r[o] = {"n_test": int(ts.sum()), "events_test": int(e[ts].sum()), "best": best, "inner_c": scores,
                "rsf": {"c": cidx(e[ts], t[ts], rr), "ci": boot_ci(e[ts], t[ts], rr, g)},
                "cox": {"c": cidx(e[ts], t[ts], rc), "ci": boot_ci(e[ts], t[ts], rc, g)},
                "paired_rsf_minus_cox": paired_delta(e[ts], t[ts], rr, rc, g)}
        print(f"seed {sd} {o}: RSF {r[o]['rsf']['c']:.4f} | Cox {r[o]['cox']['c']:.4f} | delta "
              f"{r[o]['paired_rsf_minus_cox']['delta']:+.4f} {np.round(r[o]['paired_rsf_minus_cox']['ci'], 3).tolist()} | best {best}", flush=True)
    res["per_seed"][sd] = r
    json.dump(res, open(a.out, "w"), indent=2)


def spread(v):
    return {"values": v, "mean": float(np.mean(v))} if len(v) < 2 else \
        {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "min": float(min(v)), "max": float(max(v))}


res["across_seeds"] = {f"{k}_{o}": spread([res["per_seed"][s][o][k]["c"] for s in SEEDS]) for o in OUTCOMES for k in ("rsf", "cox")}
res["across_seeds"].update({f"delta_{o}": spread([res["per_seed"][s][o]["paired_rsf_minus_cox"]["delta"] for s in SEEDS]) for o in OUTCOMES})
json.dump(res, open(a.out, "w"), indent=2)
print("WROTE ->", a.out)
