"""stage2_common.py - Stage-2 recipe shared by the nested-full and D3 scripts.

Identical to the production Stage 2 (scripts/paper_numbers.py run_cv / fit_fold, scripts/nestedcv_cox_cd.py):
NaN -> 0 (no other imputation, upstream table unchanged), per-fold z-score on the training rows
(np.std ddof 0, sd < 1e-8 -> 1), CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100,
max_iter=200), alpha = middle of the path points with 5-15 non-zero coefficients (5-40 when > 30 features,
as nestedcv_enriched_cd.py), rows with finite duration > 0, Harrell C pooled over the out-of-fold risks,
patient-clustered bootstrap (1,000 resamples, resamples with < 5 events skipped).
Nothing here changes the imputation / standardisation (the Methods/S5 description issue is handled separately).
"""
import os

import numpy as np
import pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

SYN = "/path/to/data/Phase9_V21"
OUTCOMES_VERSION = os.environ.get("CROHN_OUTCOMES_VERSION", "v3")
COHORT = os.environ.get("CROHN_COHORT", "all")
assert OUTCOMES_VERSION in ("v2", "v3"), "nested-full analyses are defined on the v2+/v3 outcome tables"
OUT_DIR = f"{SYN}/clean_cd/{OUTCOMES_VERSION}_outcomes" + ("" if COHORT == "all" else f"/{COHORT}")
SURV_TABLE = f"{OUT_DIR}/phase2_survival_cd_from_master_{OUTCOMES_VERSION}.csv"

LAB10 = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi",
         "ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_comb_sign", "ileum_fistula",
         "colon_inflammation", "ileum_mesenteric_edema"]
LAB9 = [l for l in LAB10 if l != "ileum_dwi"]      # D3 primary: the 9 findings MRE and CTE share
CLIN = ["Time_to_index", "age_at_diagnosis", "CCI_at_diagnosis", "disease_activity_5", "SES_points",
        "diagnostic_delay", "had_surgery_before", "had_steroid_dep_before", "had_biologic_switch_before",
        "had_EIM_before", "had_perianal_before", "sex", "has_clinical"]
P10 = [f"pred_{l}" for l in LAB10]
P9 = [f"pred_{l}" for l in LAB9]
C = [f"clinical_{c}" for c in CLIN]
# 11 Nov 2026: the enriched clinical model becomes the primary model. S2_PRIMARY=enriched makes the
# clinical block the 13 registry variables plus the 96 laboratory / medication columns (the former clinical_enriched),
# so "clinical" and "combined9" in every script mean the enriched sets; enriched_cols() then returns [] (no duplicate
# columns); results go to OUT_DIR/enriched_primary and the nested OOF risks to PRED_ROOT/enriched_primary (oof_csv()).
# The survival table is still read from the original folder. Unset (default "clinical13") = unchanged behaviour.
S2_PRIMARY = os.environ.get("S2_PRIMARY", "clinical13")
assert S2_PRIMARY in ("clinical13", "enriched"), S2_PRIMARY
ENRICHED_PRIMARY = S2_PRIMARY == "enriched"
if ENRICHED_PRIMARY:
    import re as _re
    _hdr = list(pd.read_csv(SURV_TABLE, nrows=0).columns)
    ENR_PRIMARY_COLS = ([c for c in _hdr if _re.match(r"lab_.*_recent_4q_", c)] +
                        [c for c in _hdr if _re.match(r"med_.*_(ever_before|active|n_courses_before|total_days_before)$", c)])
    assert len(ENR_PRIMARY_COLS) == 96, len(ENR_PRIMARY_COLS)
    C = C + ENR_PRIMARY_COLS
    OUT_DIR = f"{OUT_DIR}/enriched_primary"
    os.makedirs(OUT_DIR, exist_ok=True)
OUTCOMES = ["surgery", "steroid", "biologic"]
NBOOT = 1000


def load_surv():
    raw = pd.read_csv(SURV_TABLE, low_memory=False)
    raw["accession_number"] = raw["accession_number"].astype(str)
    for c in CLIN:
        raw[f"clinical_{c}"] = pd.to_numeric(raw[c], errors="coerce")
    return raw


def enriched_cols(df):
    if ENRICHED_PRIMARY:
        return []          # already part of C
    import re
    lab = [c for c in df.columns if re.match(r"lab_.*_recent_4q_", c)]
    med = [c for c in df.columns if re.match(r"med_.*_(ever_before|active|n_courses_before|total_days_before)$", c)]
    return lab + med


def outcome_arrays(df, o):
    e = pd.to_numeric(df[f"event_{o}"], errors="coerce").fillna(0).to_numpy().astype(bool)
    t = pd.to_numeric(df[f"duration_{o}"], errors="coerce").to_numpy(float)
    return e, t


def design(df, cols):
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)


def fit_predict(Xtr, etr, ttr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
    cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200)
    cox.fit((Xtr - mu) / sd, Surv.from_arrays(etr, ttr))
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    wide = Xtr.shape[1] > 30
    lo_n, hi_n = (5, 40) if wide else (5, 15)
    cand = np.where((nnz >= lo_n) & (nnz <= hi_n))[0]
    ai = int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - (25 if wide else 10))))
    return cox.predict((Xte - mu) / sd, alpha=cox.alphas_[ai]), int(nnz[ai]), float(cox.alphas_[ai])


def cidx(e, t, r):
    return float(concordance_index_censored(e, t, r)[0])


N_JOBS = int(os.environ.get("NFULL_N_JOBS", os.environ.get("OMP_NUM_THREADS", "8")))


def _boot_indices(g, n, seed):
    """the n patient-clustered resamples (row index arrays), fixed by seed; identical to a serial loop."""
    u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}
    rng = np.random.RandomState(seed)
    return [np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)]) for _ in range(n)]


def _c_chunk(e, t, risks, chunk):
    """C of each risk vector on each resample of the chunk; None where < 5 events or C undefined."""
    out = []
    for kk in chunk:
        if e[kk].sum() < 5:
            out.append(None); continue
        try:
            out.append([cidx(e[kk], t[kk], r[kk]) for r in risks])
        except Exception:
            out.append(None)
    return out


def _boot_values(e, t, risks, g, n, seed):
    from joblib import Parallel, delayed
    idx = _boot_indices(g, n, seed)
    chunks = [idx[i::N_JOBS] for i in range(N_JOBS)] if N_JOBS > 1 else [idx]
    res = Parallel(n_jobs=N_JOBS)(delayed(_c_chunk)(e, t, risks, c) for c in chunks) if N_JOBS > 1 \
        else [_c_chunk(e, t, risks, idx)]
    # restore the original resample order (chunk i holds resamples i, i+N, ...)
    vals = [None] * len(idx)
    for i, r in enumerate(res):
        vals[i::len(res)] = r
    return [v for v in vals if v is not None]


def boot_ci(e, t, r, g, n=NBOOT, seed=42):
    v = [x[0] for x in _boot_values(e, t, [r], g, n, seed)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def paired_delta(e, t, ra, rb, g, n=NBOOT, seed=42):
    """C(ra) - C(rb) on the same rows; patient-clustered paired bootstrap."""
    d = np.array([a - b for a, b in _boot_values(e, t, [ra, rb], g, n, seed)])
    return {"delta": cidx(e, t, ra) - cidx(e, t, rb), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "frac_boot_gt0": float((d > 0).mean()), "n_boot": int(len(d))}


# NFULL_PRED_ROOT: only for the assembly test (fake nested predictions built from the cross-fit, see test_assembly.sh)
PRED_ROOT = os.environ.get("NFULL_PRED_ROOT", f"{SYN}/predictions/nested_full_img")


def oof_csv(cohort=None):
    """stored fully nested OOF Stage-2 risks of a cohort (enriched-primary runs keep their own copy)."""
    cohort = COHORT if cohort is None else cohort
    sub = "/enriched_primary" if ENRICHED_PRIMARY else ""
    return f"{PRED_ROOT}{sub}/stage2_oof_risk_{cohort}.csv"


def load_nested_preds(k, role):
    """predictions of model (outer k, role) for its predicted fold; role = 'outer' or 'inner_j'."""
    v = pd.concat([pd.read_csv(f"{PRED_ROOT}/outer_{k}/{role}_{m}.csv") for m in ("mr", "ct")])
    v["accession_number"] = v["accession_number"].astype(str)
    assert v.accession_number.is_unique, f"duplicate accessions in outer_{k}/{role}"
    return v[["accession_number"] + P10]


def nested_designs(raw):
    """Fully nested Stage-2 design per outer fold k:
       train = survival rows of folds j != k with features from inner model (k, j) (never saw fold k or j),
       test  = survival rows of fold k with features from outer model k (never saw fold k).
    Every survival row must be covered (asserted). Returns {k: (train_df, test_df)}, original row index kept."""
    fold = raw["fold"].astype(int)
    out = {}
    for k in range(5):
        te = raw[fold == k].merge(load_nested_preds(k, "outer"), on="accession_number", how="left",
                                  validate="one_to_one").set_axis(raw.index[fold == k])
        trs = []
        for j in [f for f in range(5) if f != k]:
            tj = raw[fold == j].merge(load_nested_preds(k, f"inner_{j}"), on="accession_number", how="left",
                                      validate="one_to_one").set_axis(raw.index[fold == j])
            trs.append(tj)
        tr = pd.concat(trs)
        for name, df in (("test", te), ("train", tr)):
            miss = int(df[P10].isna().any(axis=1).sum())
            assert miss == 0, f"outer {k} {name}: {miss} survival rows without Stage-1 predictions"
        assert set(tr.index).isdisjoint(te.index) and len(tr) + len(te) == len(raw)
        out[k] = (tr, te)
    return out


def summarize(e, t, r, pid, mod, fold):
    """pooled C + CI, fold mean/sd, and MR / CT subsets with CIs."""
    fc = [cidx(e[fold == k], t[fold == k], r[fold == k]) for k in sorted(np.unique(fold))]
    out = {"n": int(len(e)), "events": int(e.sum()), "pooled": cidx(e, t, r), "ci": boot_ci(e, t, r, pid),
           "fold_c": fc, "fold_mean": float(np.mean(fc)), "fold_sd": float(np.std(fc, ddof=1))}
    for m in ("mr", "ct"):
        s = mod == m
        out[m] = {"n": int(s.sum()), "events": int(e[s].sum()), "pooled": cidx(e[s], t[s], r[s]),
                  "ci": boot_ci(e[s], t[s], r[s], pid[s])}
    return out
