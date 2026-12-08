#!/usr/bin/env python
"""paper_numbers.py - one pass over the clean-CD artefacts to produce every number
the npj Digital Medicine manuscript needs that is not already in CLEAN_CD_RESULTS.md.

Run on argus01 inside the crohn_vlm env. Writes ONE json + a few csvs for figures.

    python paper_numbers.py --out /path/to/data/Phase9_V21/clean_cd/paper_numbers
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, brier_score, integrated_brier_score, cumulative_dynamic_auc
from sksurv.util import Surv
from lifelines import CoxPHFitter, KaplanMeierFitter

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

ROOT = "/path/to/data/Phase9_V21"
CLEAN = f"{ROOT}/clean_cd"
PRED = f"{ROOT}/predictions"

LABELS = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness",
          "ileum_dwi", "ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_comb_sign",
          "ileum_fistula", "colon_inflammation", "ileum_mesenteric_edema"]
PRETTY = {"ileum_inflammation": "Ileal inflammation", "ileum_wall_enhancement": "Ileal wall enhancement",
          "ileum_wall_thickness": "Ileal wall thickening", "ileum_dwi": "Restricted diffusion (DWI)",
          "ileum_stenosis": "Ileal stenosis", "ileum_pre_stenotic_dil": "Pre-stenotic dilatation",
          "ileum_comb_sign": "Comb sign", "ileum_fistula": "Fistula",
          "colon_inflammation": "Colonic inflammation", "ileum_mesenteric_edema": "Mesenteric edema"}
CLINICAL = ["Time_to_index", "age_at_diagnosis", "CCI_at_diagnosis", "disease_activity_5",
            "SES_points", "diagnostic_delay", "had_surgery_before", "had_steroid_dep_before",
            "had_biologic_switch_before", "had_EIM_before", "had_perianal_before", "sex", "has_clinical"]
PRED_COLS = [f"pred_{l}" for l in LABELS]
CLIN_COLS = [f"clinical_{c}" for c in CLINICAL]
OUTCOMES = ["surgery", "steroid", "biologic"]
NBOOT = 1000
HORIZONS = [1.0, 3.0, 5.0]

out = {}


# ---------------------------------------------------------------- helpers
def q(x, lo=2.5, hi=97.5):
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def med_iqr(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) == 0:
        return None
    return {"median": float(s.median()), "q1": float(s.quantile(.25)), "q3": float(s.quantile(.75)), "n": int(len(s))}


def pct(mask):
    mask = pd.Series(mask).dropna()
    return {"n": int(mask.sum()), "pct": float(100 * mask.mean()) if len(mask) else None}


def cidx(e, t, risk):
    return float(concordance_index_censored(e.astype(bool), t, risk)[0])


def boot_cindex(e, t, risk, groups, n=NBOOT):
    """cluster bootstrap by patient"""
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        pick = np.random.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([idx_by_g[g] for g in pick])
        if e[ix].sum() < 5:
            continue
        try:
            vals.append(cidx(e[ix], t[ix], risk[ix]))
        except Exception:
            pass
    return q(vals) if vals else [None, None]


def fit_fold(Xtr, ytr, Xte, baseline=False):
    cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100,
                                 max_iter=200, fit_baseline_model=baseline)
    cox.fit(Xtr, ytr)
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    cand = np.where((nnz >= 5) & (nnz <= 15))[0]
    a_ix = int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - 10)))
    alpha = cox.alphas_[a_ix]
    return cox, alpha, int(nnz[a_ix])


# ---------------------------------------------------------------- load
master = pd.read_csv(MASTER_TABLE, low_memory=False)
surv_raw = pd.read_csv(SURV_TABLE, low_memory=False)
det_test = pd.read_csv(f"{CLEAN}/phase1_detection_cd_test.csv", low_memory=False)
a2 = pd.read_csv(f"{PRED}/a2_cd_all.csv")
mr_spec = pd.read_csv(f"{PRED}/v21b_mr_cd_preds.csv")
ct_spec = pd.read_csv(f"{PRED}/v21b_ct_cd_preds.csv")


def attach_preds(preds):
    """Stage-2 design matrix: master survival rows + Stage-1 finding probabilities."""
    d = surv_raw.merge(preds[["accession_number"] + PRED_COLS].drop_duplicates("accession_number"),
                       on="accession_number", how="inner").reset_index(drop=True)
    for c in CLINICAL:
        d[f"clinical_{c}"] = pd.to_numeric(d[c], errors="coerce")
    return d


surv = attach_preds(a2)
print(f"survival design matrix: {len(surv)} rows "
      f"({(surv.modality == 'mr').sum()} MR + {(surv.modality == 'ct').sum()} CT), "
      f"{surv.patient_id.nunique()} patients")

print(f"master {master.shape} | surv {surv.shape} | det_test {det_test.shape} | a2 {a2.shape}")
out["meta"] = {"n_master": int(len(master)), "n_survival": int(len(surv)),
               "n_det_test": int(len(det_test)),
               "patients_master": int(master.patient_id.nunique()),
               "patients_survival": int(surv.patient_id.nunique())}


# ================================================================ 1. TABLE 1
def table1_block(df, tag):
    b = {"n_studies": int(len(df)), "n_patients": int(df.patient_id.nunique())}
    b["centers"] = {str(k): int(v) for k, v in df["center"].value_counts(dropna=False).items()}
    # Time_to_index convention: negative = scan AFTER diagnosis -> flip for reporting
    tti = -pd.to_numeric(df.get("clinical_Time_to_index", df.get("Time_to_index")), errors="coerce")
    b["time_dx_to_imaging_years"] = med_iqr(tti)
    for src, key in [("age_at_diagnosis", "age_at_diagnosis"), ("CCI_at_diagnosis", "charlson"),
                     ("diagnostic_delay", "diagnostic_delay"), ("SES_points", "ses")]:
        col = f"clinical_{src}" if f"clinical_{src}" in df.columns else src
        b[key] = med_iqr(df[col]) if col in df.columns else None
    for src, key in [("sex", "sex_male"), ("had_surgery_before", "prior_surgery"),
                     ("had_steroid_dep_before", "prior_steroid"), ("had_biologic_switch_before", "prior_biologic"),
                     ("had_perianal_before", "perianal"), ("had_EIM_before", "eim"),
                     ("has_clinical", "has_clinical_record")]:
        col = f"clinical_{src}" if f"clinical_{src}" in df.columns else src
        b[key] = pct(pd.to_numeric(df[col], errors="coerce") > 0) if col in df.columns else None
    for o in OUTCOMES:
        if f"event_{o}" in df.columns:
            b[f"events_{o}"] = pct(pd.to_numeric(df[f"event_{o}"], errors="coerce") > 0)
            b[f"followup_{o}_years"] = med_iqr(df[f"duration_{o}"])
    return b


out["table1"] = {
    "survival_cohort": {
        "overall": table1_block(surv, "all"),
        "MRE": table1_block(surv[surv.modality == "mr"], "mr"),
        "CTE": table1_block(surv[surv.modality == "ct"], "ct"),
    },
    "detection_cohort": {
        "overall": table1_block(master, "all"),
        "MRE": table1_block(master[master.modality == "mr"], "mr"),
        "CTE": table1_block(master[master.modality == "ct"], "ct"),
    },
}
print("table1 done")


# ================================================================ 2. FINDING PREVALENCE
prev = {}
for mod, sub in [("MRE", master[master.modality == "mr"]), ("CTE", master[master.modality == "ct"]),
                 ("MRE_train", master[(master.modality == "mr") & (master.split == "train")]),
                 ("CTE_train", master[(master.modality == "ct") & (master.split == "train")])]:
    prev[mod] = {l: pct(pd.to_numeric(sub[l], errors="coerce") > 0) for l in LABELS}
out["finding_prevalence"] = prev
print("prevalence done")


# ================================================================ 3. DETECTION OPS
def det_ops(preds, labels_df, modality):
    d = labels_df[(labels_df.modality == modality) & (labels_df.IBD_subtype == "CD")].merge(
        preds, on="accession_number", suffixes=("", "_p"))
    res, aucs_boot = {}, {}
    pid = d.patient_id.astype(str).to_numpy()
    uniq = np.unique(pid)
    idx_by_g = {g: np.where(pid == g)[0] for g in uniq}
    boots = [np.concatenate([idx_by_g[g] for g in np.random.choice(uniq, len(uniq), replace=True)])
             for _ in range(NBOOT)]
    macro_b = []
    for l in LABELS:
        if modality == "ct" and l == "ileum_dwi":
            res[l] = None
            continue
        y = pd.to_numeric(d[l], errors="coerce").fillna(0).to_numpy()
        p = pd.to_numeric(d[f"pred_{l}"], errors="coerce").fillna(0).to_numpy()
        if len(np.unique(y)) < 2:
            res[l] = None
            continue
        auc = roc_auc_score(y, p)
        # Youden
        order = np.argsort(-p)
        ys = y[order]
        tps = np.cumsum(ys); fps = np.cumsum(1 - ys)
        P, N = ys.sum(), (1 - ys).sum()
        sens_c, spec_c = tps / P, 1 - fps / N
        k = int(np.argmax(sens_c + spec_c - 1))
        thr = float(p[order][k])
        yhat = (p >= thr).astype(int)
        tp = int(((yhat == 1) & (y == 1)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
        fn = int(((yhat == 0) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
        bs = []
        for ix in boots:
            yy, pp = y[ix], p[ix]
            if len(np.unique(yy)) > 1:
                bs.append(roc_auc_score(yy, pp))
        aucs_boot[l] = bs
        res[l] = {"n": int(len(y)), "prevalence_pct": float(100 * y.mean()),
                  "auc": float(auc), "ci": q(bs) if bs else [None, None],
                  "threshold": thr,
                  "sensitivity": tp / (tp + fn) if tp + fn else None,
                  "specificity": tn / (tn + fp) if tn + fp else None,
                  "ppv": tp / (tp + fp) if tp + fp else None,
                  "npv": tn / (tn + fn) if tn + fn else None}
    # macro over evaluable findings
    keys = [l for l in LABELS if res.get(l)]
    macro = float(np.mean([res[l]["auc"] for l in keys]))
    nb = min(len(aucs_boot[k]) for k in keys)
    macro_b = [float(np.mean([aucs_boot[k][i] for k in keys])) for i in range(nb)]
    return {"n_studies": int(len(d)), "per_finding": res, "macro_auc": macro,
            "macro_ci": q(macro_b), "_macro_boot": macro_b}


det = {}
for mod in ("mr", "ct"):
    det[mod] = det_ops(a2, det_test, mod)
    print(f"  A2 {mod}: macro {det[mod]['macro_auc']:.4f} {det[mod]['macro_ci']} n={det[mod]['n_studies']}")

# specialists on the same test sets (leave-one-modality-out at stage 1)
spec = {"mr": det_ops(mr_spec, det_test, "mr"), "ct": det_ops(ct_spec, det_test, "ct")}
lomo = {}
for mod in ("mr", "ct"):
    a = np.array(det[mod]["_macro_boot"]); b = np.array(spec[mod]["_macro_boot"])
    n = min(len(a), len(b))
    diff = a[:n] - b[:n]
    lomo[mod] = {"unified": det[mod]["macro_auc"], "unified_ci": det[mod]["macro_ci"],
                 "specialist": spec[mod]["macro_auc"], "specialist_ci": spec[mod]["macro_ci"],
                 "delta_unified_minus_specialist": float(np.mean(diff)), "delta_ci": q(diff),
                 "p_like_frac_favouring_unified": float((diff > 0).mean())}
    print(f"  LOMO {mod}: unified {lomo[mod]['unified']:.4f} vs specialist {lomo[mod]['specialist']:.4f} "
          f"delta {lomo[mod]['delta_unified_minus_specialist']:+.4f} {lomo[mod]['delta_ci']}")

for mod in ("mr", "ct"):
    det[mod].pop("_macro_boot"); spec[mod].pop("_macro_boot")
out["detection"] = {"unified_A2": det, "specialists": spec, "unified_vs_specialist": lomo}


# ================================================================ 4. STAGE 2
def run_cv(df, feat_cols, outcome, want_surv=False):
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    e = pd.to_numeric(df[f"event_{outcome}"], errors="coerce").fillna(0).to_numpy().astype(bool)
    t = pd.to_numeric(df[f"duration_{outcome}"], errors="coerce").to_numpy(float)
    ok = np.isfinite(t) & (t > 0)
    X, e, t = X[ok], e[ok], t[ok]
    sub = df.loc[ok].reset_index(drop=True)
    pid = sub.patient_id.astype(str).to_numpy()
    mod = sub.modality.to_numpy()
    # the patient-grouped 5-fold assignment shipped with the dataset table and shared by both
    # stages (verified: reproduces the locked clean_cd C-indices to <0.0003; GroupKFold does not)
    fcol = sub["fold"].to_numpy()
    splits = [(np.where(fcol != k)[0], np.where(fcol == k)[0]) for k in sorted(np.unique(fcol))]
    oof = np.full(len(X), np.nan)
    folds = {"combined": [], "mr": [], "ct": []}
    surv_grid, surv_oof = None, None
    alphas, nnzs = [], []
    for tr, te in splits:
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-8] = 1.0
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ytr = Surv.from_arrays(e[tr], t[tr])
        cox, alpha, nnz = fit_fold(Xtr, ytr, Xte, baseline=want_surv)
        alphas.append(float(alpha)); nnzs.append(nnz)
        oof[te] = cox.predict(Xte, alpha=alpha)
        folds["combined"].append(cidx(e[te], t[te], oof[te]))
        for m in ("mr", "ct"):
            msk = mod[te] == m
            if msk.sum() > 5 and e[te][msk].sum() >= 2:
                folds[m].append(cidx(e[te][msk], t[te][msk], oof[te][msk]))
        if want_surv:
            if surv_grid is None:
                lo, hi = np.percentile(t[e], [10, 90])
                surv_grid = np.linspace(lo, hi, 25)
                surv_oof = np.full((len(X), len(surv_grid)), np.nan)
            fns = cox.predict_survival_function(Xte, alpha=alpha)
            surv_oof[te] = np.vstack([[fn(u) for u in surv_grid] for fn in fns])
    r = {"events": int(e.sum()), "n": int(len(X)),
         "alpha_mean": float(np.mean(alphas)), "n_nonzero_mean": float(np.mean(nnzs))}
    for k, v in folds.items():
        r[k] = {"fold_mean": float(np.mean(v)) if v else None,
                "fold_sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                "folds": [float(x) for x in v]}
    r["combined"]["pooled"] = cidx(e, t, oof)
    r["combined"]["ci"] = boot_cindex(e, t, oof, pid)
    for m in ("mr", "ct"):
        msk = mod == m
        r[m]["pooled"] = cidx(e[msk], t[msk], oof[msk])
        r[m]["ci"] = boot_cindex(e[msk], t[msk], oof[msk], pid[msk])
        r[m]["n"] = int(msk.sum()); r[m]["events"] = int(e[msk].sum())
    return r, (oof, e, t, pid, mod, surv_grid, surv_oof, sub)


FEATS = {"combined": PRED_COLS + CLIN_COLS, "imaging_only": PRED_COLS, "clinical_only": CLIN_COLS}
stage2, keep = {}, {}
for o in OUTCOMES:
    stage2[o] = {}
    for fs, cols in FEATS.items():
        r, pack = run_cv(surv, cols, o, want_surv=(fs == "combined"))
        stage2[o][fs] = r
        if fs == "combined":
            keep[o] = pack
        print(f"  {o:9s} {fs:14s} comb {r['combined']['pooled']:.4f} {r['combined']['ci']} "
              f"(fold {r['combined']['fold_mean']:.4f}+-{r['combined']['fold_sd']:.4f}) "
              f"MR {r['mr']['pooled']:.4f} CT {r['ct']['pooled']:.4f}")
    d = stage2[o]["combined"]["combined"]["pooled"] - stage2[o]["clinical_only"]["combined"]["pooled"]
    stage2[o]["delta_imaging"] = float(d)
out["stage2"] = stage2


# ================================================================ 5. CALIBRATION / DCA
cal = {}
for o in OUTCOMES:
    oof, e, t, pid, mod, grid, S, sub = keep[o]
    y_all = Surv.from_arrays(e, t)
    times = grid[(grid > t.min()) & (grid < t.max())]
    Sg = S[:, [i for i, u in enumerate(grid) if u in times]] if len(times) != len(grid) else S
    ibs = float(integrated_brier_score(y_all, y_all, Sg, times))
    per_h = {}
    for h in HORIZONS:
        if h <= t.max() and (t > h).sum() > 50:
            # survival prob at h by interpolation on the grid
            sh = np.array([np.interp(h, grid, S[i]) for i in range(len(S))])
            sh = np.clip(sh, 1e-6, 1 - 1e-6)
            try:
                bs = float(brier_score(y_all, y_all, sh.reshape(-1, 1), [h])[1][0])
            except Exception:
                bs = None
            try:
                tdauc = float(cumulative_dynamic_auc(y_all, y_all, oof, [h])[0][0])
            except Exception:
                tdauc = None
            # observed KM vs mean predicted, and by risk decile -> calibration slope/intercept
            km = KaplanMeierFitter().fit(t, e)
            obs = float(1 - km.predict(h))
            predr = float(np.mean(1 - sh))
            dec = pd.qcut(oof, 10, labels=False, duplicates="drop")
            xs, ys_ = [], []
            for g in np.unique(dec):
                m2 = dec == g
                if e[m2].sum() >= 3:
                    k2 = KaplanMeierFitter().fit(t[m2], e[m2])
                    ys_.append(float(1 - k2.predict(h))); xs.append(float(np.mean(1 - sh[m2])))
            slope = icept = None
            if len(xs) >= 4:
                A = np.polyfit(xs, ys_, 1)
                slope, icept = float(A[0]), float(A[1])
            per_h[str(h)] = {"brier": bs, "td_auc": tdauc, "observed_incidence_km": obs,
                             "mean_predicted_risk": predr, "calibration_slope": slope,
                             "calibration_intercept": icept,
                             "decile_predicted": xs, "decile_observed": ys_,
                             "n_at_risk": int((t >= h).sum())}
    cal[o] = {"ibs": ibs, "ibs_grid": [float(grid.min()), float(grid.max())], "horizons": per_h}
    print(f"  calib {o}: IBS {ibs:.4f}")
out["calibration"] = cal


# DCA at several horizons for surgery (and the other two for completeness)
def dca(oof, e, t, S, grid, h, thresholds):
    sh = np.array([np.interp(h, grid, S[i]) for i in range(len(S))])
    risk = 1 - sh
    km = KaplanMeierFitter().fit(t, e)
    inc_all = float(1 - km.predict(h))
    rows = []
    n = len(risk)
    for p in thresholds:
        flag = risk >= p
        if flag.sum() < 10:
            rows.append({"threshold": p, "model": 0.0, "treat_all": inc_all - (1 - inc_all) * p / (1 - p)})
            continue
        k = KaplanMeierFitter().fit(t[flag], e[flag])
        inc_f = float(1 - k.predict(h))
        frac = flag.mean()
        nb = inc_f * frac - (1 - inc_f) * frac * p / (1 - p)
        rows.append({"threshold": float(p), "n_flagged": int(flag.sum()),
                     "model": float(nb),
                     "treat_all": float(inc_all - (1 - inc_all) * p / (1 - p))})
    return {"incidence_km": inc_all, "curve": rows}


THR = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
dca_out = {}
for o in OUTCOMES:
    oof, e, t, pid, mod, grid, S, sub = keep[o]
    dca_out[o] = {str(h): dca(oof, e, t, S, grid, h, THR) for h in HORIZONS if h < t.max()}
    if "5.0" in dca_out[o]:
        c = dca_out[o]["5.0"]
        print(f"  DCA {o} 5y: incidence {c['incidence_km']:.3f}  NB@10% {c['curve'][1]['model']:.4f} "
              f"vs treat-all {c['curve'][1]['treat_all']:.4f}")
out["dca"] = dca_out


# ================================================================ 6. LOCO (MR centres)
loco = {}
mrs = surv[(surv.modality == "mr") & surv.center.notna()].reset_index(drop=True)
for fs, cols in FEATS.items():
    per_center = {}
    for c in sorted(mrs.center.unique()):
        tr = mrs[mrs.center != c]; te = mrs[mrs.center == c]
        if len(te) < 50:
            continue
        Xtr = tr[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
        Xte = te[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        etr = tr.event_surgery.astype(bool).to_numpy(); ttr = tr.duration_surgery.astype(float).to_numpy()
        ete = te.event_surgery.astype(bool).to_numpy(); tte = te.duration_surgery.astype(float).to_numpy()
        ok_tr = ttr > 0; ok_te = tte > 0
        cox, alpha, _ = fit_fold(Xtr[ok_tr], Surv.from_arrays(etr[ok_tr], ttr[ok_tr]), Xte[ok_te])
        r = cox.predict(Xte[ok_te], alpha=alpha)
        ci = boot_cindex(ete[ok_te], tte[ok_te], r, te.patient_id.astype(str).to_numpy()[ok_te], n=500)
        per_center[str(c)] = {"n": int(ok_te.sum()), "events": int(ete[ok_te].sum()),
                              "c_index": cidx(ete[ok_te], tte[ok_te], r), "ci": ci}
    vals = [v["c_index"] for v in per_center.values()]
    loco[fs] = {"per_center": per_center, "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1))}
    print(f"  LOCO {fs}: {loco[fs]['mean']:.4f} +- {loco[fs]['sd']:.4f}  " +
          " ".join(f"{k}={v['c_index']:.3f}" for k, v in per_center.items()))
out["loco_surgery"] = loco


# ================================================================ 7. HAZARD RATIOS
hr = {}
for o in OUTCOMES:
    d = surv.copy()
    cols = PRED_COLS + CLIN_COLS
    X = d[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = (X - X.mean()) / X.std().replace(0, 1)
    # drop constant columns (e.g. the prior-event flag inside a no-prior cohort); lifelines cannot fit them
    X = X.loc[:, X.std() > 0]
    X["T"] = pd.to_numeric(d[f"duration_{o}"], errors="coerce")
    X["E"] = pd.to_numeric(d[f"event_{o}"], errors="coerce").fillna(0).astype(int)
    X["pid"] = d.patient_id.astype(str).values
    X = X[X["T"] > 0].dropna(subset=["T"])
    best = None
    for pen in (0.1,):
        cph = CoxPHFitter(penalizer=pen, l1_ratio=0.0)
        cph.fit(X, duration_col="T", event_col="E", cluster_col="pid", robust=True)
        best = cph
    s = best.summary
    hr[o] = {}
    for f in [c for c in cols if c in s.index]:
        pretty = PRETTY.get(f.replace("pred_", ""), f.replace("clinical_", ""))
        src = "imaging" if f.startswith("pred_") else "clinical"
        hr[o][f] = {"label": pretty if src == "imaging" else f.replace("clinical_", ""),
                    "source": src,
                    "coef": float(s.loc[f, "coef"]), "hr": float(s.loc[f, "exp(coef)"]),
                    "ci": [float(s.loc[f, "exp(coef) lower 95%"]), float(s.loc[f, "exp(coef) upper 95%"])],
                    "p": float(s.loc[f, "p"])}
    top = sorted(hr[o].items(), key=lambda kv: -abs(np.log(kv[1]["hr"])))[:6]
    print(f"  HR {o}: " + " ".join(f"{k.replace('pred_','').replace('clinical_','')}={v['hr']:.2f}" for k, v in top))
out["hazard_ratios"] = hr


# ================================================================ 8. STAGE-2 UNIFIED vs SPECIALIST
spec_all = pd.concat([mr_spec, ct_spec], ignore_index=True)
surv_spec = attach_preds(spec_all)
print(f"  specialist-derived survival rows: {len(surv_spec)} (unified {len(surv)})")
s2spec = {}
for o in OUTCOMES:
    r, _ = run_cv(surv_spec, PRED_COLS + CLIN_COLS, o)
    ru = stage2[o]["combined"]
    s2spec[o] = {
        "specialist": {k: r[k] for k in ("combined", "mr", "ct", "events", "n")},
        "unified": {k: ru[k] for k in ("combined", "mr", "ct", "events", "n")},
        "delta_combined": float(ru["combined"]["pooled"] - r["combined"]["pooled"]),
        "delta_mr": float(ru["mr"]["pooled"] - r["mr"]["pooled"]),
        "delta_ct": float(ru["ct"]["pooled"] - r["ct"]["pooled"]),
    }
    print(f"  S2 {o}: unified {ru['combined']['pooled']:.4f} vs specialist {r['combined']['pooled']:.4f} "
          f"(delta {s2spec[o]['delta_combined']:+.4f}; fold SD {ru['combined']['fold_sd']:.4f})")
out["stage2_unified_vs_specialist"] = s2spec


# ================================================================ write
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{OUT_DIR}/paper_numbers")
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out + ".json", "w") as f:
    json.dump(out, f, indent=2, default=float)
print("WROTE", args.out + ".json")
