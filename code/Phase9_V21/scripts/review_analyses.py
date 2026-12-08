#!/usr/bin/env python
"""review_analyses.py - the three CPU analyses requested by the review round:

  A. one-examination-per-patient sensitivity (earliest scan per patient)
  B. proportional-hazards tests for the principal predictors
  C. enriched clinical comparator (13 clinical + pre-imaging labs/medications)

Merges results into clean_cd/paper_numbers.json under keys
'sensitivity_one_exam', 'ph_tests', 'enriched_clinical'.
"""
import json, re, warnings
import numpy as np
import pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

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

CLEAN = "/path/to/data/Phase9_V21/clean_cd"
PRED = "/path/to/data/Phase9_V21/predictions"
LAB = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi",
       "ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_comb_sign", "ileum_fistula",
       "colon_inflammation", "ileum_mesenteric_edema"]
CLIN = ["Time_to_index", "age_at_diagnosis", "CCI_at_diagnosis", "disease_activity_5", "SES_points",
        "diagnostic_delay", "had_surgery_before", "had_steroid_dep_before", "had_biologic_switch_before",
        "had_EIM_before", "had_perianal_before", "sex", "has_clinical"]
P = [f"pred_{l}" for l in LAB]
C = [f"clinical_{c}" for c in CLIN]
OUTCOMES = ["surgery", "steroid", "biologic"]

raw = pd.read_csv(SURV_TABLE, low_memory=False)
a2 = pd.read_csv(f"{PRED}/a2_cd_all.csv")
d = raw.merge(a2[["accession_number"] + P].drop_duplicates("accession_number"),
              on="accession_number", how="inner").reset_index(drop=True)
for c in CLIN:
    d[f"clinical_{c}"] = pd.to_numeric(d[c], errors="coerce")

# pre-imaging labs/meds only: recent-4-quarters lab summaries + medication history/active flags
lab_cols = [c for c in d.columns if re.match(r"lab_.*_recent_4q_", c)]
med_cols = [c for c in d.columns if re.match(r"med_.*_(ever_before|active|n_courses_before|total_days_before)$", c)]
ENR = lab_cols + med_cols
print(f"rows {len(d)} | enriched clinical adds {len(lab_cols)} lab + {len(med_cols)} med columns")


def boot_ci(e, t, r, g, n=1000):
    u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}; v = []
    for _ in range(n):
        k = np.concatenate([ix[x] for x in np.random.choice(u, len(u), replace=True)])
        if e[k].sum() < 5:
            continue
        try:
            v.append(concordance_index_censored(e[k], t[k], r[k])[0])
        except Exception:
            pass
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]


def run_cv(df, cols, outcome):
    """5-fold CV on the shipped fold column; pooled OOF C-index + patient-clustered CI."""
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    e = pd.to_numeric(df[f"event_{outcome}"], errors="coerce").fillna(0).to_numpy().astype(bool)
    t = pd.to_numeric(df[f"duration_{outcome}"], errors="coerce").to_numpy(float)
    ok = np.isfinite(t) & (t > 0)
    X, e, t = X[ok], e[ok], t[ok]
    sub = df.loc[ok]
    pid = sub.patient_id.astype(str).to_numpy()
    f = sub["fold"].to_numpy()
    oof = np.full(len(X), np.nan)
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
        oof[te] = cox.predict((X[te] - mu) / sd, alpha=cox.alphas_[ai])
        if e[te].sum() >= 2:
            folds.append(float(concordance_index_censored(e[te], t[te], oof[te])[0]))
    return {"n": int(len(X)), "events": int(e.sum()),
            "pooled": float(concordance_index_censored(e, t, oof)[0]),
            "ci": boot_ci(e, t, oof, pid),
            "fold_mean": float(np.mean(folds)), "fold_sd": float(np.std(folds, ddof=1))}


out = {}

# ================================================================ A. one exam per patient
# Earliest examination = the scan with the LONGEST follow-up to event/censor (durations are all
# measured from the imaging date, so within a patient the earliest scan has the maximal duration);
# ties (e.g. both administratively censored at 10y) broken by Time_to_index then accession.
d["_rank"] = list(zip(-pd.to_numeric(d.duration_surgery, errors="coerce").fillna(-1),
                      -pd.to_numeric(d.Time_to_index, errors="coerce").fillna(-1e9),
                      d.accession_number.astype(str)))
first = d.loc[d.groupby("patient_id")["_rank"].idxmin()].drop(columns="_rank")
print(f"one-exam subset: {len(first)} studies ({(first.modality == 'mr').sum()} MR / "
      f"{(first.modality == 'ct').sum()} CT)")
sens = {"rule": "earliest examination per patient = maximal follow-up duration "
                "(tie-break: Time_to_index, accession)",
        "n": int(len(first)),
        "n_mr": int((first.modality == "mr").sum()), "n_ct": int((first.modality == "ct").sum())}
for o in OUTCOMES:
    sens[o] = {}
    for fs, cols in (("combined", P + C), ("imaging_only", P), ("clinical_only", C)):
        r = run_cv(first, cols, o)
        sens[o][fs] = r
        print(f"  ONE-EXAM {o:9s} {fs:14s} {r['pooled']:.4f} {r['ci']} ({r['events']} ev)")
out["sensitivity_one_exam"] = sens

# ================================================================ B. proportional hazards
ph = {}
for o in OUTCOMES:
    cols = P + C
    X = d[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = (X - X.mean()) / X.std().replace(0, 1)
    # drop constant columns (e.g. the prior-event flag inside a no-prior cohort); lifelines cannot fit them
    X = X.loc[:, X.std() > 0]
    X["T"] = pd.to_numeric(d[f"duration_{o}"], errors="coerce")
    X["E"] = pd.to_numeric(d[f"event_{o}"], errors="coerce").fillna(0).astype(int)
    X = X[X["T"] > 0].dropna(subset=["T"])
    cph = CoxPHFitter(penalizer=0.1, l1_ratio=0.0)
    cph.fit(X, duration_col="T", event_col="E")
    res = proportional_hazard_test(cph, X, time_transform="rank")
    tbl = res.summary  # index = variable, columns test_statistic, p
    ph[o] = {v: {"test_statistic": float(tbl.loc[v, "test_statistic"]),
                 "p": float(tbl.loc[v, "p"])}
             for v in tbl.index.get_level_values(0).unique()}
    worst = sorted(ph[o].items(), key=lambda kv: kv[1]["p"])[:5]
    print(f"  PH {o}: smallest p -> " + ", ".join(f"{k.replace('pred_','').replace('clinical_','')}"
          f"={v['p']:.3g}" for k, v in worst))
out["ph_tests"] = {"method": "Schoenfeld residuals, rank time-transform, lifelines "
                             "proportional_hazard_test on the ridge Cox fit", "results": ph}

# ================================================================ C. enriched clinical comparator
enr = {"n_lab_features": len(lab_cols), "n_med_features": len(med_cols),
       "note": "labs restricted to the recent-4-quarters window before imaging; medications to "
               "history/active-at-imaging flags. Only MRE rows carry linked clinical data, so the "
               "enriched comparator is evaluated on the MRE subset as well as the full cohort."}
mr_rows = d[d.modality == "mr"].reset_index(drop=True)
for scope, df_scope in (("all", d), ("mr_only", mr_rows)):
    enr[scope] = {}
    for o in OUTCOMES:
        enr[scope][o] = {}
        for fs, cols in (("clinical13", C), ("clinical_enriched", C + ENR),
                         ("combined13", P + C), ("combined_enriched", P + C + ENR)):
            r = run_cv(df_scope, cols, o)
            enr[scope][o][fs] = r
        c13 = enr[scope][o]["clinical13"]["pooled"]; ce = enr[scope][o]["clinical_enriched"]["pooled"]
        m13 = enr[scope][o]["combined13"]["pooled"]; me = enr[scope][o]["combined_enriched"]["pooled"]
        print(f"  ENRICHED[{scope}] {o:9s} clin13 {c13:.4f} -> enriched {ce:.4f} | "
              f"comb13 {m13:.4f} -> comb-enr {me:.4f} | imaging adds over enriched: {m13 - ce:+.4f}")
out["enriched_clinical"] = enr

# ================================================================ merge
j = json.load(open(f"{OUT_DIR}/paper_numbers.json"))
j.update(out)
json.dump(j, open(f"{OUT_DIR}/paper_numbers.json", "w"), indent=2, default=float)
print("MERGED -> paper_numbers.json")
