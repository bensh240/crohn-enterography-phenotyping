#!/usr/bin/env python
"""nestedcv_cox_cd.py - the leakage-fix headline number.

Stage-1 was retrained per outer fold (job 16352/16357/16358); each study's finding
probabilities now come from the model that NEVER saw that patient. This script
fits the identical production Cox head on those clean OOF probabilities with the
same shipped fold column, and reports the end-to-end C-index to compare with the
locked (partially in-sample) 0.791 / 0.655 / 0.643.

Run on Argus01 (crohn_vlm env, CPU). Writes clean_cd/nestedcv_cox_cd.json.
"""
import json, warnings, glob
import numpy as np
import pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv
from sklearn.metrics import roc_auc_score

import os as _os
# Outcome-table version. v2 (default, 2026-10-05): events from time_to_X.1 + real censoring, built by
# Phase9_V21/survival/build_outcomes_v2.py; outputs go to clean_cd/v2_outcomes/. v3 (2026-10-06) = v2 + prior-event
# flags filled from time_to_X.0 < 0 for every exam (build_outcomes_v3.py); outputs go to clean_cd/v3_outcomes/.
# v1 = the published tables; outputs then go to clean_cd/ (overwrites the v1 results of record).
OUTCOMES_VERSION = _os.environ.get("CROHN_OUTCOMES_VERSION", "v3")
_CLEAN_DIR = "/path/to/data/Phase9_V21/clean_cd"
OUT_DIR = f"{_CLEAN_DIR}/{OUTCOMES_VERSION}_outcomes" if OUTCOMES_VERSION != "v1" else _CLEAN_DIR
# CROHN_COHORT=no_prior_<outcome>: v2 subset without that prior event (make_no_prior_subsets.py)
COHORT = _os.environ.get("CROHN_COHORT", "all")
if COHORT != "all":
    assert OUTCOMES_VERSION != "v1", "cohort subsets exist only for v2+"
    OUT_DIR = f"{OUT_DIR}/{COHORT}"
SURV_TABLE = (f"{OUT_DIR}/phase2_survival_cd_from_master_{OUTCOMES_VERSION}.csv" if OUTCOMES_VERSION != "v1"
              else f"{_CLEAN_DIR}/phase2_survival_cd_from_master.csv")
MASTER_TABLE = (f"{OUT_DIR}/master_clean_cd_{OUTCOMES_VERSION}.csv" if OUTCOMES_VERSION != "v1"
                else f"{_CLEAN_DIR}/master_clean_cd.csv")

warnings.filterwarnings("ignore")
np.random.seed(42)

SYN = "/path/to/data/Phase9_V21"
# CROHN_NESTED_TAG selects predictions/<tag>/fold_k/ (default nestedcv_cd = jobs 16352/16357/16358, V20 warm start).
# A non-default tag (e.g. nestedcv_clean_b) also suffixes the output JSON and the config, so no existing result is overwritten.
NESTED_TAG = _os.environ.get("CROHN_NESTED_TAG", "nestedcv_cd")
_TAG_SFX = "" if NESTED_TAG == "nestedcv_cd" else f"_{NESTED_TAG}"
CLEAN = f"{SYN}/clean_cd"
LAB = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi",
       "ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_comb_sign", "ileum_fistula",
       "colon_inflammation", "ileum_mesenteric_edema"]
CLIN = ["Time_to_index", "age_at_diagnosis", "CCI_at_diagnosis", "disease_activity_5", "SES_points",
        "diagnostic_delay", "had_surgery_before", "had_steroid_dep_before", "had_biologic_switch_before",
        "had_EIM_before", "had_perianal_before", "sex", "has_clinical"]
P = [f"pred_{l}" for l in LAB]
C = [f"clinical_{c}" for c in CLIN]
OUTCOMES = ["surgery", "steroid", "biologic"]

# 1) assemble nested OOF predictions: fold k's test rows predicted by model k
preds, det_rows = [], []
for k in range(5):
    test = pd.read_csv(f"{SYN}/data_clean_cd_cv5/fold_{k}/test.csv", low_memory=False)
    for mod in ("mr", "ct"):
        f = f"{SYN}/predictions/{NESTED_TAG}/fold_{k}/a2_{mod}_test.csv"
        pr = pd.read_csv(f)
        pr["nested_fold"] = k
        preds.append(pr[["accession_number", "nested_fold"] + P])
        m = pr.merge(test, on="accession_number", suffixes=("", "_lbl"))
        m = m[m["modality"] == mod] if "modality" in m.columns else m
        aucs = []
        for c in LAB:
            if c == "ileum_dwi" and mod == "ct":
                continue
            if c not in m.columns:
                continue
            y = pd.to_numeric(m[c], errors="coerce")
            ok = y.notna()
            y = y[ok].astype(int).values
            p = m.loc[ok, f"pred_{c}"].astype(float).values
            if len(np.unique(y)) < 2:
                continue
            aucs.append(roc_auc_score(y, p))
        det_rows.append({"fold": k, "modality": mod, "macro_auc": float(np.mean(aucs)), "n": int(len(m))})
oof = pd.concat(preds).drop_duplicates("accession_number").reset_index(drop=True)
print(f"nested OOF predictions: {len(oof)} unique studies")

det = pd.DataFrame(det_rows)
det_summary = {mod: {"mean": float(det[det.modality == mod].macro_auc.mean()),
                     "sd": float(det[det.modality == mod].macro_auc.std(ddof=1))}
               for mod in ("mr", "ct")}
print("nested detection macro-AUC:", det_summary)

# 2) merge with the survival master, identical recipe to production
raw = pd.read_csv(SURV_TABLE, low_memory=False)
d = raw.merge(oof, on="accession_number", how="inner").reset_index(drop=True)
print(f"survival rows matched with nested preds: {len(d)} / {len(raw)}")
for c in CLIN:
    d[f"clinical_{c}"] = pd.to_numeric(d[c], errors="coerce")
X = d[P + C].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
pid = d.patient_id.astype(str).to_numpy()
mod = d.modality.to_numpy()
fold = d["fold"].to_numpy()
mismatch = int((d["fold"].astype(int) != d["nested_fold"].astype(int)).sum())
print(f"fold-column vs nested-fold mismatches: {mismatch}")

IMG_IDX = list(range(10)); CLIN_IDX = list(range(10, 23)); ALL_IDX = list(range(23))


def fit_cox(Xtr, etr, ttr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200)
    cox.fit(Xtr, Surv.from_arrays(etr, ttr))
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    cand = np.where((nnz >= 5) & (nnz <= 15))[0]
    ai = int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - 10)))
    return cox.predict(Xte, alpha=cox.alphas_[ai])


def boot_ci(e, t, r, g, n=1000):
    u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}; v = []
    for _ in range(n):
        kk = np.concatenate([ix[x] for x in np.random.choice(u, len(u), replace=True)])
        if e[kk].sum() < 5: continue
        try: v.append(concordance_index_censored(e[kk], t[kk], r[kk])[0])
        except Exception: pass
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


out = {"config": {"stage1": ("nested: per-outer-fold retrained a2 (token+FiLM), jobs 16352/16357/16358" if not _TAG_SFX
                             else f"nested: per-outer-fold retrained a2 (token+FiLM), predictions/{NESTED_TAG}"),
                  "stage2": "identical production Coxnet, shipped fold column",
                  "n_rows": int(len(d))},
       "nested_detection_macro_auc": {"per_fold": det_rows, "summary": det_summary}}
for o in OUTCOMES:
    e = pd.to_numeric(d[f"event_{o}"], errors="coerce").fillna(0).to_numpy().astype(bool)
    t = pd.to_numeric(d[f"duration_{o}"], errors="coerce").to_numpy(float)
    ok = np.isfinite(t) & (t > 0)
    Xo, eo, to, po, mo, fo = X[ok], e[ok], t[ok], pid[ok], mod[ok], fold[ok]
    res = {}
    for name, idx in (("imaging", IMG_IDX), ("clinical", CLIN_IDX), ("combined", ALL_IDX)):
        r = np.full(len(Xo), np.nan)
        fold_cs = []
        for k in sorted(np.unique(fo)):
            tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
            r[te] = fit_cox(Xo[tr][:, idx], eo[tr], to[tr], Xo[te][:, idx])
            fold_cs.append(float(concordance_index_censored(eo[te], to[te], r[te])[0]))
        res[name] = {"pooled": float(concordance_index_censored(eo, to, r)[0]),
                     "ci": boot_ci(eo, to, r, po),
                     "fold_mean": float(np.mean(fold_cs)), "fold_sd": float(np.std(fold_cs, ddof=1))}
        if name == "combined":
            for m in ("mr", "ct"):
                msk = mo == m
                res[name][m] = float(concordance_index_censored(eo[msk], to[msk], r[msk])[0])
    out[o] = res
    print(f"{o}: imaging {res['imaging']['pooled']:.4f} | clinical {res['clinical']['pooled']:.4f} | "
          f"combined {res['combined']['pooled']:.4f} {res['combined']['ci']} "
          f"(fold {res['combined']['fold_mean']:.3f}+-{res['combined']['fold_sd']:.3f}) "
          f"mr {res['combined']['mr']:.3f} ct {res['combined']['ct']:.3f}")

json.dump(out, open(f"{OUT_DIR}/nestedcv_cox_cd{_TAG_SFX}.json", "w"), indent=2)
print("WROTE ->", f"{OUT_DIR}/nestedcv_cox_cd{_TAG_SFX}.json")
