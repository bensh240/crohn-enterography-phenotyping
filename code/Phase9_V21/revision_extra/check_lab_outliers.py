"""check_lab_outliers.py (11 Nov 2026) - read-only sensitivity of the enriched primary model to extreme laboratory values.
Found: one MRE examination has calprotectin median / max of 2.6e6 / 5.3e6 (cohort 99.9th percentile about 7,000), which
gives it a biologic-switch linear predictor of 290 and a pooled biologic calibration slope of 0.005.
Variants of the fully nested Stage-2 Cox (same designs, same alpha rule, combined9 = 9 findings + 109 columns):
  as_is        stored recipe (gate: C equals the stored OOF C)
  one_missing  the two calprotectin cells of that single examination set to missing (0 before standardisation)
  winsor       every laboratory median / max column clipped to the [0.1, 99.9] percentiles of the TRAINING rows of the fold
Reports pooled C, calibration slope (Cox on the OOF linear predictor) and the range of the linear predictor. Prints only.
  S2_PRIMARY=enriched CROHN_COHORT=labfix CROHN_OUTCOMES_VERSION=v3 python revision_extra/check_lab_outliers.py
"""
import re
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv

sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
from stage2_common import COHORT, S2_PRIMARY, P9, C, OUTCOMES, load_surv, design, outcome_arrays, cidx, nested_designs, oof_csv  # noqa: E402

warnings.filterwarnings("ignore")
print("cohort", COHORT, "primary", S2_PRIMARY, "clinical columns", len(C))
raw = load_surv().reset_index(drop=True)
designs = nested_designs(raw)
oof = pd.read_csv(oof_csv())
cols = P9 + C
CONT = [i for i, c in enumerate(cols) if re.match(r"lab_.*_recent_4q_(median|max)$", c)]
assert len(CONT) == 40
BAD_ACC = "ID_REDACTED_04"
BAD = [cols.index("lab_CALPROTECTIN_recent_4q_median"), cols.index("lab_CALPROTECTIN_recent_4q_max")]
norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def fit(Xtr, etr, ttr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
    cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200)
    cox.fit((Xtr - mu) / sd, Surv.from_arrays(etr, ttr))
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    cand = np.where((nnz >= 5) & (nnz <= 40))[0]
    ai = int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - 25)))
    return cox.predict((Xte - mu) / sd, alpha=cox.alphas_[ai])


def prep(variant, Xtr, Xte, acc_tr, acc_te):
    Xtr, Xte = Xtr.copy(), Xte.copy()
    if variant == "one_missing":
        for X, acc in ((Xtr, acc_tr), (Xte, acc_te)):
            X[np.ix_(acc == BAD_ACC, BAD)] = 0.0
    if variant == "winsor":
        lo, hi = np.percentile(Xtr[:, CONT], 0.1, axis=0), np.percentile(Xtr[:, CONT], 99.9, axis=0)
        Xtr[:, CONT] = np.clip(Xtr[:, CONT], lo, hi); Xte[:, CONT] = np.clip(Xte[:, CONT], lo, hi)
    return Xtr, Xte


def slope(e, t, lp):
    df = pd.DataFrame({"lp": lp, "T": t, "E": e.astype(int)})
    return float(CoxPHFitter().fit(df, "T", "E").params_["lp"])


for o in OUTCOMES:
    e, t = outcome_arrays(raw, o); ok = np.isfinite(t) & (t > 0)
    stored = cidx(e[ok], t[ok], oof[f"risk_{o}_combined9"].to_numpy()[ok])
    for variant in ("as_is", "one_missing", "winsor"):
        r = pd.Series(np.nan, index=raw.index)
        for k, (tr, te) in designs.items():
            etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
            oktr, okte = np.isfinite(ttr) & (ttr > 0), np.isfinite(tte) & (tte > 0)
            Xtr, Xte = prep(variant, design(tr, cols)[oktr], design(te, cols)[okte],
                            norm(tr.accession_number).to_numpy()[oktr], norm(te.accession_number).to_numpy()[okte])
            r.loc[te.index[okte]] = fit(Xtr, etr[oktr], ttr[oktr], Xte)
        rr = r[ok].to_numpy(); c = cidx(e[ok], t[ok], rr)
        if variant == "as_is":
            assert abs(c - stored) < 1e-9, (c, stored)
        mod = raw.modality.to_numpy()[ok]
        print(f"{o:8s} {variant:11s} C {c:.4f} (MRE {cidx(e[ok][mod == 'mr'], t[ok][mod == 'mr'], rr[mod == 'mr']):.4f}, CTE "
              f"{cidx(e[ok][mod == 'ct'], t[ok][mod == 'ct'], rr[mod == 'ct']):.4f}) | calibration slope {slope(e[ok], t[ok], rr):.3f} | "
              f"linear predictor min {rr.min():.2f} p99.9 {np.percentile(rr, 99.9):.2f} max {rr.max():.2f}", flush=True)
