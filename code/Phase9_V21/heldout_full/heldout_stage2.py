"""heldout_stage2.py - Stage 2 of a held-out validation (loco_A/B/C, out_3T, ct_GE, ct_PHILIPS).

Full-system hold-out: the Cox (production recipe, nested_full/stage2_common.py, unchanged) is fit on the survival rows
of the pool (patients with no exam in G) with features from the 5 inner models (each pool fold j predicted by a model
that saw neither fold j nor G), and scores the held-out rows G with the outer model's features (never saw G).
Reported: C on G with patient-clustered CI (9 findings primary, 10 sensitivity, imaging / clinical / combined),
subgroups (modality; field strength in Centre B), Stage-1 detection macro-AUC on G, and on the same G rows:
  ref_nested    : the fully nested OOF risk (internal 5-fold estimate) -> paired delta = cost of leaving G out
  ref_s2only    : Stage-2-only hold-out (old LOCO design) with the nested features -> effect of also leaving G out of Stage 1

  CROHN_OUTCOMES_VERSION=v3 python heldout_full/heldout_stage2.py --exp loco_A     (Argus01, CPU)
Writes clean_cd/v3_outcomes/heldout_full_<exp>.json (refuses to overwrite unless NFULL_OVERWRITE=1).
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nested_full"))
sys.path.insert(0, HERE)
from stage2_common import (SYN, OUT_DIR, OUTCOMES_VERSION, LAB10, P10, P9, C, OUTCOMES, load_surv, design, oof_csv,  # noqa: E402
                           outcome_arrays, fit_predict, cidx, boot_ci, paired_delta)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
a = ap.parse_args()
EXP = a.exp
HOLD = f"{SYN}/data_heldout_full/{EXP}"
PRED = os.environ.get("HFULL_PRED_ROOT", f"{SYN}/predictions/heldout_full_img") + f"/{EXP}"
OUT = f"{OUT_DIR}/heldout_full_{EXP}.json"
if os.environ.get("HFULL_PRED_ROOT"):
    OUT = f"{os.environ['HFULL_PRED_ROOT']}/TEST_{EXP}.json"
if os.path.exists(OUT) and os.environ.get("NFULL_OVERWRITE") != "1":
    sys.exit(f"REFUSE: {OUT} exists")


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def preds(role):
    # a modality absent from a set is written as a header-only file; leave it out of the concat
    v = pd.concat([d for d in (pd.read_csv(f"{PRED}/{role}_{m}.csv") for m in ("mr", "ct")) if len(d)])
    v["accession_number"] = norm(v.accession_number)
    assert v.accession_number.is_unique
    return v[["accession_number"] + P10]


raw = load_surv().reset_index(drop=True)
raw["accession_number"] = norm(raw.accession_number)
G = set(norm(pd.read_csv(f"{HOLD}/heldout.csv", dtype=str).accession_number))
EXCL = set(norm(pd.read_csv(f"{HOLD}/excluded.csv", dtype=str).accession_number))
pids_G = set(raw.loc[raw.accession_number.isin(G), "patient_id"].astype(str))
raw["grp"] = np.where(raw.accession_number.isin(G), "G", np.where(raw.accession_number.isin(EXCL), "excl", "pool"))
assert not (set(raw.loc[raw.grp == "pool", "patient_id"].astype(str)) & pids_G), "pool patient also in G"
fold = raw["fold"].astype(int)

# Stage-2 design: pool rows <- inner_j (fold j), G rows <- outer
parts = [raw[(raw.grp == "pool") & (fold == j)].merge(preds(f"inner_{j}"), on="accession_number", how="left",
                                                       validate="one_to_one").set_axis(raw.index[(raw.grp == "pool") & (fold == j)])
         for j in range(5)]
tr = pd.concat(parts)
te = raw[raw.grp == "G"].merge(preds("outer"), on="accession_number", how="left", validate="one_to_one").set_axis(
    raw.index[raw.grp == "G"])
for nm, df in (("train", tr), ("test", te)):
    miss = int(df[P10].isna().any(axis=1).sum())
    assert miss == 0, f"{EXP} {nm}: {miss} rows without predictions"

# reference features: nested_full outer predictions (each fold k from outer model k)
nested = pd.concat([pd.read_csv(f"{SYN}/predictions/nested_full_img/outer_{k}/outer_{m}.csv")
                    for k in range(5) for m in ("mr", "ct")])
nested["accession_number"] = norm(nested.accession_number)
nest_all = raw.merge(nested[["accession_number"] + P10], on="accession_number", how="left",
                     validate="one_to_one").set_axis(raw.index)
nested_oof = pd.read_csv(oof_csv())
nested_oof["accession_number"] = norm(nested_oof.accession_number)
nested_oof = nested_oof.set_index("accession_number")

FS = {"imaging9": P9, "clinical": C, "combined9": P9 + C, "imaging10": P10, "combined10": P10 + C}
res = {"config": {"exp": EXP, "outcomes_version": OUTCOMES_VERSION,
                  "n_heldout_survival_rows": int((raw.grp == "G").sum()), "n_pool_survival_rows": int((raw.grp == "pool").sum()),
                  "n_excluded_survival_rows": int((raw.grp == "excl").sum()),
                  "design": "Cox fit on pool rows (inner cross-fitted features), scored on G (outer model features)"}}

# Stage-1 detection on G (outer model), all subtypes, MR 10 findings / CT 9
gt = pd.read_csv(f"{HOLD}/outer/test.csv", low_memory=False)
gt["accession_number"] = norm(gt.accession_number)
gm = gt.merge(preds("outer"), on="accession_number", how="inner", validate="one_to_one")
res["detection_on_G"] = {}
for mod in ("mr", "ct"):
    mm = gm[gm.modality == mod]
    if len(mm) < 20:
        continue
    labs = [l for l in LAB10 if not (mod == "ct" and l == "ileum_dwi")]
    per = {l: float(roc_auc_score(mm[l].astype(int), mm[f"pred_{l}"])) for l in labs if mm[l].nunique() > 1}
    res["detection_on_G"][mod] = {"n": int(len(mm)), "macro_auc": float(np.mean(list(per.values()))), "per_label": per}

for o in OUTCOMES:
    etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
    oktr, okte = np.isfinite(ttr) & (ttr > 0), np.isfinite(tte) & (tte > 0)
    e, t = ete[okte], tte[okte]
    sub = te[okte]
    pid = sub.patient_id.astype(str).to_numpy(); mod = sub.modality.to_numpy()
    out, risks = {"n": int(okte.sum()), "events": int(e.sum()), "n_train": int(oktr.sum()), "events_train": int(etr[oktr].sum())}, {}
    for fs, cols in FS.items():
        r, nz, _ = fit_predict(design(tr, cols)[oktr], etr[oktr], ttr[oktr], design(te, cols)[okte])
        risks[fs] = r
        out[fs] = {"pooled": cidx(e, t, r), "ci": boot_ci(e, t, r, pid), "nnz": nz}
        for m in ("mr", "ct"):
            s = mod == m
            if s.sum() >= 20 and e[s].sum() >= 5:
                out[fs][m] = {"n": int(s.sum()), "events": int(e[s].sum()), "pooled": cidx(e[s], t[s], r[s]),
                              "ci": boot_ci(e[s], t[s], r[s], pid[s])}
    # field strength split inside the held-out Centre B exams (field from groups.py)
    if EXP in ("loco_B", "out_3T"):
        from groups import stage1_table
        fmap = stage1_table().set_index("acc").field
        fld = sub.accession_number.map(fmap).fillna("unknown").to_numpy()
        out["by_field"] = {}
        for fv in ("1.5", "3.0"):
            s = fld == fv
            if s.sum() >= 20 and e[s].sum() >= 5:
                out["by_field"][fv] = {"n": int(s.sum()), "events": int(e[s].sum()),
                                       "combined9": cidx(e[s], t[s], risks["combined9"][s]),
                                       "ci": boot_ci(e[s], t[s], risks["combined9"][s], pid[s])}
    # references on the same G rows
    ref_n = nested_oof.loc[sub.accession_number, f"risk_{o}_combined9"].to_numpy()
    Xp = design(nest_all.loc[tr.index], P9 + C)[oktr]
    Xg = design(nest_all.loc[te.index], P9 + C)[okte]
    ref_s2 = fit_predict(Xp, etr[oktr], ttr[oktr], Xg)[0]
    out["ref_nested_combined9"] = {"pooled": cidx(e, t, ref_n)}
    out["ref_s2only_holdout_combined9"] = {"pooled": cidx(e, t, ref_s2)}
    out["paired"] = {"combined9_minus_clinical": paired_delta(e, t, risks["combined9"], risks["clinical"], pid),
                     "combined9_minus_combined10": paired_delta(e, t, risks["combined9"], risks["combined10"], pid),
                     "heldout_minus_nested": paired_delta(e, t, risks["combined9"], ref_n, pid),
                     "heldout_minus_s2only": paired_delta(e, t, risks["combined9"], ref_s2, pid)}
    res[o] = out
    print(f"{EXP} {o:9s} G n={out['n']} ev={out['events']} | combined9 {out['combined9']['pooled']:.4f} {out['combined9']['ci']} | "
          f"clinical {out['clinical']['pooled']:.4f} | nested on G {out['ref_nested_combined9']['pooled']:.4f} | "
          f"S2-only {out['ref_s2only_holdout_combined9']['pooled']:.4f}", flush=True)
    json.dump(res, open(OUT, "w"), indent=2)
print("WROTE ->", OUT)
