#!/usr/bin/env python
"""nestedcv_enriched_cd.py - review round 3 item: rerun the enriched clinical
comparator with the NESTED Stage-1 probabilities (no leakage anywhere).
Identical run_cv to review_analyses.py (incl. the widened cap for >30 features).
Writes clean_cd/nestedcv_enriched_cd.json.
"""
import json, re, warnings
import numpy as np
import pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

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

# nested OOF stage-1 probabilities
preds = []
for k in range(5):
    for mod in ("mr", "ct"):
        pr = pd.read_csv(f"{SYN}/predictions/{NESTED_TAG}/fold_{k}/a2_{mod}_test.csv")
        preds.append(pr[["accession_number"] + P])
oof = pd.concat(preds).drop_duplicates("accession_number")

raw = pd.read_csv(SURV_TABLE, low_memory=False)
d = raw.merge(oof, on="accession_number", how="inner").reset_index(drop=True)
for c in CLIN:
    d[f"clinical_{c}"] = pd.to_numeric(d[c], errors="coerce")
lab_cols = [c for c in d.columns if re.match(r"lab_.*_recent_4q_", c)]
med_cols = [c for c in d.columns if re.match(r"med_.*_(ever_before|active|n_courses_before|total_days_before)$", c)]
ENR = lab_cols + med_cols
print(f"rows {len(d)} | {len(lab_cols)} lab + {len(med_cols)} med columns")


def boot_ci(e, t, r, g, n=1000):
    u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}; v = []
    for _ in range(n):
        kk = np.concatenate([ix[x] for x in np.random.choice(u, len(u), replace=True)])
        if e[kk].sum() < 5: continue
        try: v.append(concordance_index_censored(e[kk], t[kk], r[kk])[0])
        except Exception: pass
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def run_cv(df, cols, outcome):
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    e = pd.to_numeric(df[f"event_{outcome}"], errors="coerce").fillna(0).to_numpy().astype(bool)
    t = pd.to_numeric(df[f"duration_{outcome}"], errors="coerce").to_numpy(float)
    ok = np.isfinite(t) & (t > 0)
    X, e, t = X[ok], e[ok], t[ok]
    sub = df.loc[ok]
    pid = sub.patient_id.astype(str).to_numpy()
    f = sub["fold"].to_numpy()
    r = np.full(len(X), np.nan)
    folds = []
    for k in sorted(np.unique(f)):
        tr, te = np.where(f != k)[0], np.where(f == k)[0]
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-8] = 1.0
        cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200)
        cox.fit((X[tr] - mu) / sd, Surv.from_arrays(e[tr], t[tr]))
        nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
        lo_n, hi_n = (5, 15) if len(cols) <= 30 else (5, 40)
        cand = np.where((nnz >= lo_n) & (nnz <= hi_n))[0]
        ai = int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - (10 if len(cols) <= 30 else 25))))
        r[te] = cox.predict((X[te] - mu) / sd, alpha=cox.alphas_[ai])
        if e[te].sum() >= 2:
            folds.append(float(concordance_index_censored(e[te], t[te], r[te])[0]))
    return {"n": int(len(X)), "events": int(e.sum()),
            "pooled": float(concordance_index_censored(e, t, r)[0]),
            "ci": boot_ci(e, t, r, pid),
            "fold_mean": float(np.mean(folds)), "fold_sd": float(np.std(folds, ddof=1))}


out = {"config": "enriched comparator on NESTED stage-1 OOF probabilities; run_cv identical to review_analyses.py"
                 + (f"; predictions/{NESTED_TAG}" if _TAG_SFX else "")}
mr_rows = d[d.modality == "mr"].reset_index(drop=True)
for scope, df_scope in (("all", d), ("mr_only", mr_rows)):
    out[scope] = {}
    for o in OUTCOMES:
        out[scope][o] = {}
        for fs, cols in (("clinical_enriched", C + ENR), ("combined13_nested", P + C),
                         ("combined_enriched_nested", P + C + ENR)):
            out[scope][o][fs] = run_cv(df_scope, cols, o)
        ce = out[scope][o]["clinical_enriched"]["pooled"]
        m13 = out[scope][o]["combined13_nested"]["pooled"]
        me = out[scope][o]["combined_enriched_nested"]["pooled"]
        print(f"NESTED-ENR[{scope}] {o:9s} clin-enr {ce:.4f} | comb13-nested {m13:.4f} | "
              f"comb-enr-nested {me:.4f} | imaging adds over enriched: {me - ce:+.4f}")

json.dump(out, open(f"{OUT_DIR}/nestedcv_enriched_cd{_TAG_SFX}.json", "w"), indent=2)
print("WROTE ->", f"{OUT_DIR}/nestedcv_enriched_cd{_TAG_SFX}.json")
