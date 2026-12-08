"""check_coxnet_maxiter.py (11 Nov 2026) - does the Coxnet iteration cap (max_iter=200, production recipe) matter for the
enriched primary model (118 columns)? sksurv warns "Optimization terminated early" for these fits. Read-only: refits the
fully nested Stage-2 Cox (same designs, same alpha rule) with max_iter 200 and 100000 and compares pooled C and the
per-row risks. Prints only.   S2_PRIMARY=enriched CROHN_COHORT=labfix CROHN_OUTCOMES_VERSION=v3 python check_coxnet_maxiter.py
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv

sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
from stage2_common import (COHORT, S2_PRIMARY, P9, C, OUTCOMES, load_surv, design, outcome_arrays, cidx,  # noqa: E402
                           nested_designs, oof_csv)

print("cohort", COHORT, "primary", S2_PRIMARY, "n clinical cols", len(C))
raw = load_surv().reset_index(drop=True)
designs = nested_designs(raw)
oof = pd.read_csv(oof_csv())


def fit(Xtr, etr, ttr, Xte, max_iter):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
    cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=max_iter)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cox.fit((Xtr - mu) / sd, Surv.from_arrays(etr, ttr))
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    wide = Xtr.shape[1] > 30
    lo_n, hi_n = (5, 40) if wide else (5, 15)
    cand = np.where((nnz >= lo_n) & (nnz <= hi_n))[0]
    ai = int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - (25 if wide else 10))))
    return cox.predict((Xte - mu) / sd, alpha=cox.alphas_[ai]), int(nnz[ai]), ai, len(cox.alphas_), len(w)


for name, cols in (("combined9", P9 + C), ("clinical", C)):
    for o in OUTCOMES:
        out = {}
        for mi in (200, 100000):
            r = pd.Series(np.nan, index=raw.index); info = []
            for k, (tr, te) in designs.items():
                etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
                oktr, okte = np.isfinite(ttr) & (ttr > 0), np.isfinite(tte) & (tte > 0)
                rr, nz, ai, na, nw = fit(design(tr, cols)[oktr], etr[oktr], ttr[oktr], design(te, cols)[okte], mi)
                r.loc[te.index[okte]] = rr; info.append((nz, ai, na, nw))
            e, t = outcome_arrays(raw, o); ok = np.isfinite(t) & (t > 0)
            out[mi] = (cidx(e[ok], t[ok], r[ok].to_numpy()), r[ok].to_numpy(), info)
        c200, c1e5 = out[200][0], out[100000][0]
        stored = cidx(e[ok], t[ok], oof[f"risk_{o}_{name}"].to_numpy()[ok]) if f"risk_{o}_{name}" in oof else float("nan")
        rho = float(pd.Series(out[200][1]).corr(pd.Series(out[100000][1]), method="spearman"))
        print(f"{name:9s} {o:8s} C max_iter=200 {c200:.6f} (stored OOF {stored:.6f}) | max_iter=1e5 {c1e5:.6f} | diff {c1e5 - c200:+.6f} | "
              f"Spearman risks {rho:.5f}\n    (nnz, alpha idx, n alphas, warnings) 200: {out[200][2]}\n    1e5: {out[100000][2]}", flush=True)
