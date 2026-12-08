#!/usr/bin/env python
"""make_km_tertiles.py - pooled OOF risk tertiles per outcome for the KM figures and for
CrohnSight's reference_km.json (deliverables/crohnsight_api/make_reference_km.py).

Same protocol as paper_numbers.py / export_production_cox.py: combined 23 features, shipped
patient-grouped `fold` column, per-fold standardisation, Coxnet l1_ratio 0.5, alpha = midpoint
of the path keeping 5-15 non-zero coefficients. Tertiles = 1/3 and 2/3 quantiles of the pooled
OOF risk. Writes OUT_DIR/km_tertiles_{surgery,steroid,biologic}.csv (risk, tertile, e, t, pid).
"""
import os
import numpy as np, pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored

import os as _os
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

PRED = "/path/to/data/Phase9_V21/predictions"
LABELS = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi",
          "ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_comb_sign", "ileum_fistula",
          "colon_inflammation", "ileum_mesenteric_edema"]
CLINICAL = ["Time_to_index", "age_at_diagnosis", "CCI_at_diagnosis", "disease_activity_5", "SES_points",
            "diagnostic_delay", "had_surgery_before", "had_steroid_dep_before", "had_biologic_switch_before",
            "had_EIM_before", "had_perianal_before", "sex", "has_clinical"]
FEATS = [f"pred_{l}" for l in LABELS] + [f"clinical_{c}" for c in CLINICAL]

surv = pd.read_csv(SURV_TABLE, low_memory=False)
a2 = pd.read_csv(f"{PRED}/a2_cd_all.csv")
d = surv.merge(a2[["accession_number"] + FEATS[:10]].drop_duplicates("accession_number"),
               on="accession_number", how="inner").reset_index(drop=True)
for c in CLINICAL:
    d[f"clinical_{c}"] = pd.to_numeric(d[c], errors="coerce")
X_all = d[FEATS].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)

for o in ("surgery", "steroid", "biologic"):
    e = pd.to_numeric(d[f"event_{o}"], errors="coerce").fillna(0).to_numpy().astype(bool)
    t = pd.to_numeric(d[f"duration_{o}"], errors="coerce").to_numpy(float)
    ok = np.isfinite(t) & (t > 0)
    X, e, t, fold, pid = X_all[ok], e[ok], t[ok], d.loc[ok, "fold"].to_numpy(), d.loc[ok, "patient_id"].to_numpy()
    risk = np.full(len(X), np.nan)
    for k in sorted(np.unique(fold)):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-8] = 1.0
        cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200)
        cox.fit((X[tr] - mu) / sd, Surv.from_arrays(e[tr], t[tr]))
        nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
        cand = np.where((nnz >= 5) & (nnz <= 15))[0]
        a_ix = int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - 10)))
        risk[te] = cox.predict((X[te] - mu) / sd, alpha=cox.alphas_[a_ix])
    q1, q2 = np.quantile(risk, [1 / 3, 2 / 3])
    ter = np.where(risk <= q1, "LOW", np.where(risk <= q2, "MEDIUM", "HIGH"))
    out = pd.DataFrame({"risk": risk, "tertile": ter, "e": e, "t": t, "pid": pid})
    out.to_csv(f"{OUT_DIR}/km_tertiles_{o}.csv", index=False)
    print(f"{o}: OOF C {concordance_index_censored(e, t, risk)[0]:.4f} | events by tertile",
          out.groupby("tertile").e.sum().to_dict(), "->", f"{OUT_DIR}/km_tertiles_{o}.csv")
