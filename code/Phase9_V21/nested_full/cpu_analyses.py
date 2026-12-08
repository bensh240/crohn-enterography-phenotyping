"""cpu_analyses.py - pre-specified CPU analyses (paper/revision_r1/02_response_matrix.md section 2, 07_work_plan.md)
on the FULLY nested features (nested_full_stage2.py design: Cox fit on inner cross-fitted features of folds != k,
scored on outer model k's features). Every model is refit inside the nested design; nothing is tuned on a test fold.
Primary features = 9 shared findings + 13 clinical (combined9). Outcomes v3. Bootstrap = patient-clustered.

  A4  landmark 30 / 90 days (D4): rows still at risk at L, time reset to t - L, refit; paired vs the full-cohort model
  A5  MRE with a clinical record (has_clinical = 1): clinical / imaging / combined / enriched refit in the subset
  A6  CTE only: prior-event flags vs imaging + flags refit on CT; unified model's C on CT for reference
  A8  competing risk of death: Aalen-Johansen CIF vs 1 - KM at 1 / 3 / 5 y, overall and by OOF risk tertile
  A9  calibration at 5 y: conventional slope (Cox on the OOF linear predictor, robust SE), O/E, flexible
      calibration (Austin 2020: Cox on a restricted cubic spline of cloglog(predicted risk)) -> ICI, E50, E90;
      overall, by centre and by modality
  A10 decision curve at 5 y: clinical vs combined9 (all rows); clinical_enriched vs combined9_enriched (MRE with record)
  A13 performance by centre / vendor / field strength / CT vendor (Stage-2 C and Stage-1 detection AUC)
  A18 random survival forest, grid tuned by inner CV inside each outer training set (surgery)
  A19 Coxnet alpha by inner CV inside each outer training set vs the fixed nnz rule
  A20 reporting facts: reverse-KM follow-up, EPV, imaging date range

  CROHN_OUTCOMES_VERSION=v3 python nested_full/cpu_analyses.py [--only A4,A9]     (Argus01, crohn_vlm, CPU)
Writes clean_cd/v3_outcomes/nested_full_img_cpu_<A>.json, one file per analysis (refuses to overwrite).
"""
import argparse
import json
import os
import sqlite3
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stage2_common import (SYN, OUT_DIR, COHORT, OUTCOMES_VERSION, LAB10, P10, P9, C, OUTCOMES, PRED_ROOT, load_surv,  # noqa: E402
                           enriched_cols, design, outcome_arrays, fit_predict, cidx, boot_ci, paired_delta,
                           nested_designs, oof_csv)

warnings.filterwarnings("ignore")
TEST = bool(os.environ.get("NFULL_PRED_ROOT"))
ap = argparse.ArgumentParser()
ap.add_argument("--only", default="A4,A5,A6,A8,A9,A10,A13,A18,A19,A20")
ap.add_argument("--rsf-outcomes", default="surgery")
args = ap.parse_args()
TODO = args.only.split(",")


def out_path(a):
    return f"{PRED_ROOT}/TEST_cpu_{a}.json" if TEST else f"{OUT_DIR}/nested_full_img_cpu_{a}.json"


for a in TODO:
    if os.path.exists(out_path(a)) and os.environ.get("NFULL_OVERWRITE") != "1":
        sys.exit(f"REFUSE: {out_path(a)} exists")

raw = load_surv().reset_index(drop=True)
ENR = enriched_cols(raw)
designs = nested_designs(raw)
oof = pd.read_csv(f"{PRED_ROOT}/TEST_oof.csv" if TEST else oof_csv())
assert (oof.accession_number.astype(str).to_numpy() == raw.accession_number.to_numpy()).all()
HIST = ["had_surgery_before", "had_steroid_dep_before", "had_biologic_switch_before", "had_EIM_before", "had_perianal_before"]
FLAGS = [f"clinical_{c}" for c in HIST]
H5 = 5.0
meta = {"outcomes_version": OUTCOMES_VERSION, "cohort": COHORT, "test_mode": TEST, "features_primary": "P9 + 13 clinical"}


def save(a, obj):
    obj = {"config": meta, **obj}
    json.dump(obj, open(out_path(a), "w"), indent=2, default=float)
    print(f"WROTE {a} -> {out_path(a)}", flush=True)


def alpha_rule(cox, p):
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    lo, hi = (5, 40) if p > 30 else (5, 15)
    cand = np.where((nnz >= lo) & (nnz <= hi))[0]
    return int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - (25 if p > 30 else 10))))


def nested_refit(cols, o, rows=None, tshift=0.0, baseline=False, alpha_fn=None):
    """OOF over raw rows inside the nested design. rows: bool Series (subset, applied to train and test);
    tshift: landmark (years) -> rows with t > tshift, time t - tshift. Returns (risk, pred5 or None, nnz list)."""
    r = pd.Series(np.nan, index=raw.index); p5 = pd.Series(np.nan, index=raw.index); nnzs = []
    for k, (tr, te) in designs.items():
        if rows is not None:
            tr, te = tr[rows[tr.index]], te[rows[te.index]]
        etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
        oktr = np.isfinite(ttr) & (ttr > tshift); okte = np.isfinite(tte) & (tte > tshift)
        Xtr, Xte = design(tr, cols)[oktr], design(te, cols)[okte]
        etr, ttr = etr[oktr], ttr[oktr] - tshift
        if not baseline and alpha_fn is None:
            pr, nz, _ = fit_predict(Xtr, etr, ttr, Xte)
            r.loc[te.index[okte]] = pr; nnzs.append(nz); continue
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
        cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200,
                                     fit_baseline_model=baseline)
        cox.fit((Xtr - mu) / sd, Surv.from_arrays(etr, ttr))
        ai = alpha_fn(cox, Xtr, etr, ttr, tr[oktr]) if alpha_fn else alpha_rule(cox, Xtr.shape[1])
        Z = (Xte - mu) / sd
        r.loc[te.index[okte]] = cox.predict(Z, alpha=cox.alphas_[ai])
        nnzs.append(int((np.abs(cox.coef_[:, ai]) > 1e-6).sum()))
        if baseline:
            fns = cox.predict_survival_function(Z, alpha=cox.alphas_[ai])
            p5.loc[te.index[okte]] = [1.0 - float(fn(min(H5, fn.x[-1]))) for fn in fns]
    return r, (p5 if baseline else None), nnzs


def arrays(o, rows=None, tshift=0.0):
    e, t = outcome_arrays(raw, o)
    ok = np.isfinite(t) & (t > tshift)
    if rows is not None:
        ok &= rows.to_numpy()
    return ok, e[ok], t[ok] - tshift, raw.patient_id.astype(str).to_numpy()[ok], raw.modality.to_numpy()[ok]


def cblock(e, t, r, g):
    return {"n": int(len(e)), "events": int(e.sum()), "c": cidx(e, t, r), "ci": boot_ci(e, t, r, g)}


# ------------------------------------------------------------------ A4 landmark
if "A4" in TODO:
    res = {}
    for L in (30, 90):
        Ly = L / 365.25; res[f"L{L}"] = {}
        for o in OUTCOMES:
            ok, e, t, g, mod = arrays(o, tshift=Ly)
            d = {}
            risks = {fs: nested_refit(cols, o, tshift=Ly)[0][ok].to_numpy()
                     for fs, cols in (("combined9", P9 + C), ("imaging9", P9), ("clinical", C))}
            for fs, rr in risks.items():
                d[fs] = cblock(e, t, rr, g)
                for m in ("mr", "ct"):
                    s = mod == m; d[fs][m] = {"n": int(s.sum()), "events": int(e[s].sum()), "c": cidx(e[s], t[s], rr[s])}
            full = oof[f"risk_{o}_combined9"].to_numpy()[ok]
            d["full_cohort_model_on_same_rows"] = cblock(e, t, full, g)
            d["paired_landmark_minus_full"] = paired_delta(e, t, risks["combined9"], full, g)
            d["paired_combined9_minus_clinical"] = paired_delta(e, t, risks["combined9"], risks["clinical"], g)
            ea, ta = outcome_arrays(raw, o)
            d["excluded_events_le_L"] = int((ea & (ta <= Ly)).sum()); d["excluded_censored_le_L"] = int((~ea & (ta <= Ly)).sum())
            res[f"L{L}"][o] = d
            print(f"A4 L{L} {o}: n {d['combined9']['n']} ev {d['combined9']['events']} C {d['combined9']['c']:.4f} "
                  f"(full model same rows {d['full_cohort_model_on_same_rows']['c']:.4f})", flush=True)
    save("A4", res)

# ------------------------------------------------------------------ A5 MRE with clinical record
if "A5" in TODO:
    rows = pd.Series((raw.modality == "mr") & (pd.to_numeric(raw.has_clinical, errors="coerce") == 1), index=raw.index)
    res = {"n_rows": int(rows.sum())}
    for o in OUTCOMES:
        ok, e, t, g, _ = arrays(o, rows=rows)
        rk = {fs: nested_refit(cols, o, rows=rows)[0][ok].to_numpy() for fs, cols in
              (("clinical", C), ("imaging9", P9), ("combined9", P9 + C), ("clinical_enriched", C + ENR),
               ("combined9_enriched", P9 + C + ENR))}
        res[o] = {fs: cblock(e, t, rr, g) for fs, rr in rk.items()}
        res[o]["paired"] = {"combined9_minus_clinical": paired_delta(e, t, rk["combined9"], rk["clinical"], g),
                            "combined9_enriched_minus_clinical_enriched": paired_delta(e, t, rk["combined9_enriched"], rk["clinical_enriched"], g),
                            "combined9_enriched_minus_combined9": paired_delta(e, t, rk["combined9_enriched"], rk["combined9"], g)}
        print(f"A5 {o}: clin {res[o]['clinical']['c']:.4f} comb9 {res[o]['combined9']['c']:.4f} "
              f"enr {res[o]['clinical_enriched']['c']:.4f} comb9+enr {res[o]['combined9_enriched']['c']:.4f}", flush=True)
    save("A5", res)

# ------------------------------------------------------------------ A6 CTE only
if "A6" in TODO:
    rows = pd.Series(raw.modality.eq("ct").to_numpy(), index=raw.index)
    nz_flags = [f for f in FLAGS if pd.to_numeric(raw.loc[rows, f], errors="coerce").fillna(0).abs().sum() > 0]
    res = {"n_rows": int(rows.sum()), "flags_used": nz_flags}
    for o in OUTCOMES:
        ok, e, t, g, _ = arrays(o, rows=rows)
        rk = {fs: nested_refit(cols, o, rows=rows)[0][ok].to_numpy() for fs, cols in
              (("flags", nz_flags), ("imaging9", P9), ("imaging9_flags", P9 + nz_flags))}
        rk["unified_combined9"] = oof[f"risk_{o}_combined9"].to_numpy()[ok]
        res[o] = {fs: cblock(e, t, rr, g) for fs, rr in rk.items()}
        res[o]["paired"] = {"imaging9_flags_minus_flags": paired_delta(e, t, rk["imaging9_flags"], rk["flags"], g),
                            "unified_minus_ct_refit": paired_delta(e, t, rk["unified_combined9"], rk["imaging9_flags"], g)}
        print(f"A6 {o}: flags {res[o]['flags']['c']:.4f} img9+flags {res[o]['imaging9_flags']['c']:.4f} "
              f"unified {res[o]['unified_combined9']['c']:.4f}", flush=True)
    save("A6", res)

# ------------------------------------------------------------------ A6E CTE only, full clinical block (11 Nov 2026)
if "A6E" in TODO:
    rows = pd.Series(raw.modality.eq("ct").to_numpy(), index=raw.index)
    Cct = [c for c in C if pd.to_numeric(raw.loc[rows, c], errors="coerce").fillna(0).abs().sum() > 0]
    res = {"n_rows": int(rows.sum()), "n_clinical_columns": len(C), "n_clinical_columns_nonzero_on_ct": len(Cct),
           "clinical_columns_nonzero_on_ct": Cct}
    for o in OUTCOMES:
        ok, e, t, g, _ = arrays(o, rows=rows)
        rk = {fs: nested_refit(cols, o, rows=rows)[0][ok].to_numpy() for fs, cols in
              (("clinical", Cct), ("imaging9", P9), ("combined9", P9 + Cct))}
        rk["unified_combined9"] = oof[f"risk_{o}_combined9"].to_numpy()[ok]
        res[o] = {fs: cblock(e, t, rr, g) for fs, rr in rk.items()}
        res[o]["paired"] = {"combined9_minus_clinical": paired_delta(e, t, rk["combined9"], rk["clinical"], g),
                            "unified_minus_ct_refit": paired_delta(e, t, rk["unified_combined9"], rk["combined9"], g)}
        print(f"A6E {o}: clinical {res[o]['clinical']['c']:.4f} img9+clinical {res[o]['combined9']['c']:.4f} "
              f"unified {res[o]['unified_combined9']['c']:.4f}", flush=True)
    save("A6E", res)

# ------------------------------------------------------------------ A8 competing risk of death
if "A8" in TODO:
    from lifelines import AalenJohansenFitter, KaplanMeierFitter
    con = sqlite3.connect("file:/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db?mode=ro", uri=True)
    dd = pd.read_sql('SELECT accession_number, "Time_to_death" FROM outcomes', con); con.close()
    dd["accession_number"] = dd.accession_number.astype(str)
    death = raw.accession_number.map(dict(zip(dd.accession_number, pd.to_numeric(dd.Time_to_death, errors="coerce"))))
    res = {}
    for o in OUTCOMES:
        e, t = outcome_arrays(raw, o)
        dth = (~e) & death.notna().to_numpy() & (death.to_numpy() > 0) & (np.abs(death.to_numpy() - t) < 1e-6)
        ev = np.where(e, 1, np.where(dth, 2, 0))
        risk = oof[f"risk_{o}_combined9"].to_numpy()
        terc = pd.qcut(risk, 3, labels=["low", "mid", "high"]).astype(str)
        d = {"n": int(len(ev)), "events": int((ev == 1).sum()), "deaths_competing": int((ev == 2).sum())}
        for grp in ("all", "low", "mid", "high"):
            s = np.ones(len(ev), bool) if grp == "all" else terc == grp
            aj = AalenJohansenFitter(calculate_variance=False).fit(t[s], ev[s], event_of_interest=1)
            km = KaplanMeierFitter().fit(t[s], ev[s] == 1)
            d[grp] = {f"{h}y": {"cif_aj": float(aj.predict(h)), "one_minus_km": float(1 - km.predict(h))} for h in (1, 3, 5)}
        res[o] = d
        print(f"A8 {o}: deaths {d['deaths_competing']} | 5y AJ {d['all']['5y']['cif_aj']:.4f} vs 1-KM {d['all']['5y']['one_minus_km']:.4f}", flush=True)
    save("A8", res)


# ------------------------------------------------------------------ A9 calibration
def rcs_basis(x, knots):
    k = np.asarray(knots); kk = len(k)
    def p3(v): return np.maximum(v, 0) ** 3
    cols = [x]
    for j in range(kk - 2):
        cols.append((p3(x - k[j]) - p3(x - k[-2]) * (k[-1] - k[j]) / (k[-1] - k[-2])
                     + p3(x - k[-1]) * (k[-2] - k[j]) / (k[-1] - k[-2])) / (k[-1] - k[0]) ** 2)
    return np.column_stack(cols)


def calib(e, t, pred5, lp, g):
    from lifelines import CoxPHFitter, KaplanMeierFitter
    df = pd.DataFrame({"T": t, "E": e.astype(int), "lp": lp, "g": g})
    slope = CoxPHFitter().fit(df[["T", "E", "lp", "g"]], "T", "E", cluster_col="g", robust=True)
    sl = float(slope.params_["lp"]); se = float(slope.standard_errors_["lp"])
    km5 = 1.0 - float(KaplanMeierFitter().fit(t, e).predict(H5))
    p = np.clip(pred5, 1e-6, 1 - 1e-6); cll = np.log(-np.log(1 - p))
    B = rcs_basis(cll, np.percentile(cll, [10, 50, 90]))
    dfb = pd.DataFrame(B, columns=[f"b{i}" for i in range(B.shape[1])]); dfb["T"] = t; dfb["E"] = e.astype(int)
    # 11 Nov 2026: the unpenalised spline fit did not converge for one subgroup of the enriched-primary run
    # (lifelines ConvergenceError); fall back to a smaller Newton step, then to a small ridge penalty, and record it.
    from lifelines.exceptions import ConvergenceError
    flex_fit = "default"
    try:
        cf = CoxPHFitter().fit(dfb, "T", "E")
    except ConvergenceError:
        try:
            cf = CoxPHFitter().fit(dfb, "T", "E", fit_options={"step_size": 0.25}); flex_fit = "step_size 0.25"
        except ConvergenceError:
            cf = CoxPHFitter(penalizer=1e-3).fit(dfb, "T", "E"); flex_fit = "ridge penalizer 1e-3"
    obs = 1.0 - cf.predict_survival_function(dfb.drop(columns=["T", "E"]), times=[H5]).to_numpy().ravel()
    err = np.abs(obs - p)
    return {"n": int(len(e)), "events": int(e.sum()), "slope": sl, "slope_ci": [sl - 1.96 * se, sl + 1.96 * se],
            "mean_pred_5y": float(p.mean()), "km_obs_5y": km5, "o_over_e": km5 / float(p.mean()),
            "ici": float(err.mean()), "e50": float(np.median(err)), "e90": float(np.percentile(err, 90)),
            **({} if flex_fit == "default" else {"flexible_fit": flex_fit})}


if "A9" in TODO:
    res = {}
    for o in OUTCOMES:
        r, p5, _ = nested_refit(P9 + C, o, baseline=True)
        ok, e, t, g, mod = arrays(o)
        lp, pred5 = r[ok].to_numpy(), p5[ok].to_numpy()
        cen = raw.center.astype(str).to_numpy()[ok]
        d = {"all": calib(e, t, pred5, lp, g)}
        for m in ("mr", "ct"):
            s = mod == m; d[m] = calib(e[s], t[s], pred5[s], lp[s], g[s])
        for c in sorted(set(cen)):
            for m in ("mr", "ct"):
                s = (cen == c) & (mod == m)
                if s.sum() >= 100 and e[s].sum() >= 20:
                    d[f"{c}_{m}"] = calib(e[s], t[s], pred5[s], lp[s], g[s])
        d["c_check_vs_stage2"] = cidx(e, t, lp)
        res[o] = d
        print(f"A9 {o}: slope {d['all']['slope']:.3f} {np.round(d['all']['slope_ci'], 3).tolist()} O/E {d['all']['o_over_e']:.3f} "
              f"ICI {d['all']['ici']:.4f}", flush=True)
    save("A9", res)


# ------------------------------------------------------------------ A10 decision curve
def dca(e, t, pred5, thr):
    from lifelines import KaplanMeierFitter
    n = len(e); out = []
    all_risk = 1.0 - float(KaplanMeierFitter().fit(t, e).predict(H5))
    for pt in thr:
        tr = pred5 >= pt; nt = int(tr.sum())
        if nt < 10:
            nb = 0.0
        else:
            pk = 1.0 - float(KaplanMeierFitter().fit(t[tr], e[tr]).predict(H5))
            nb = (pk * nt - (1 - pk) * nt * pt / (1 - pt)) / n
        out.append(nb)
    treat_all = [all_risk - (1 - all_risk) * pt / (1 - pt) for pt in thr]
    return out, treat_all


if "A10" in TODO:
    thr = np.round(np.arange(0.01, 0.51, 0.01), 2)
    res = {"thresholds": thr.tolist(), "horizon_years": H5}
    rows_mr = pd.Series((raw.modality == "mr") & (pd.to_numeric(raw.has_clinical, errors="coerce") == 1), index=raw.index)
    for o in OUTCOMES:
        res[o] = {}
        for scope, rows, fsets in (("all", None, (("clinical", C), ("combined9", P9 + C))),
                                   ("mr_with_record", rows_mr, (("clinical", C), ("combined9", P9 + C),
                                                                ("clinical_enriched", C + ENR), ("combined9_enriched", P9 + C + ENR)))):
            ok, e, t, g, _ = arrays(o, rows=rows)
            d = {}
            for fs, cols in fsets:
                _, p5, _ = nested_refit(cols, o, rows=rows, baseline=True)
                nb, ta = dca(e, t, p5[ok].to_numpy(), thr)
                d[fs] = nb; d["treat_all"] = ta
                # bootstrap CI at 10/20/30%
                u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}; rng = np.random.RandomState(42); bs = []
                pp = p5[ok].to_numpy()
                for _ in range(200):
                    kk = np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)])
                    bs.append(dca(e[kk], t[kk], pp[kk], [0.10, 0.20, 0.30])[0])
                d[f"{fs}_ci_10_20_30"] = np.percentile(np.array(bs), [2.5, 97.5], axis=0).T.tolist()
            res[o][scope] = d
            print(f"A10 {o} {scope}: NB@20% " + " ".join(f"{fs} {d[fs][19]:.4f}" for fs, _ in fsets), flush=True)
    save("A10", res)

# ------------------------------------------------------------------ A13 subgroups
if "A13" in TODO:
    sys.path.insert(0, os.path.join(HERE, "..", "heldout_full"))
    from groups import stage1_table
    s1 = stage1_table().set_index("acc")
    norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    acc = norm(raw.accession_number)
    keys = {"centre": acc.map(s1.centre), "vendor": acc.map(s1.vendor), "field": acc.map(s1.field)}
    res = {"stage2": {}, "stage1": {}}
    for o in OUTCOMES:
        ok, e, t, g, mod = arrays(o)
        r = oof[f"risk_{o}_combined9"].to_numpy()[ok]
        res["stage2"][o] = {}
        grp = (raw.modality.astype(str) + "|" + keys["centre"].fillna("?") + "|" + keys["vendor"].fillna("?") + "|"
               + keys["field"].fillna("?")).to_numpy()[ok]
        for by in ("centre", "vendor", "field"):
            lab = (raw.modality.astype(str) + "|" + keys[by].fillna("?")).to_numpy()[ok]
            for v in sorted(set(lab)):
                s = lab == v
                if s.sum() >= 50 and e[s].sum() >= 10:
                    res["stage2"][o][f"{by}:{v}"] = cblock(e[s], t[s], r[s], g[s])
        for v in sorted(set(grp)):
            s = grp == v
            if s.sum() >= 50 and e[s].sum() >= 10:
                res["stage2"][o][f"cell:{v}"] = cblock(e[s], t[s], r[s], g[s])
    pr = pd.concat([pd.read_csv(f"{PRED_ROOT}/outer_{k}/outer_{m}.csv") for k in range(5) for m in ("mr", "ct")])
    pr["acc"] = norm(pr.accession_number)
    s1r = s1.reset_index()
    m = s1r.merge(pr.drop(columns=["accession_number", "modality"]), on="acc", how="inner", validate="one_to_one")
    m["cell"] = m["mod"] + "|" + m.centre + "|" + m.vendor + "|" + m.field.astype(str)
    for by in ("centre", "vendor", "field", "cell"):
        col = m[by] if by == "cell" else m["mod"] + "|" + m[by].astype(str)
        for v in sorted(set(col)):
            mm = m[col == v]
            if len(mm) < 50:
                continue
            labs = [l for l in LAB10 if not (mm["mod"].iloc[0] == "ct" and l == "ileum_dwi") and mm[l].nunique() > 1]
            res["stage1"][f"{by}:{v}"] = {"n": int(len(mm)), "macro_auc": float(np.mean([roc_auc_score(mm[l].astype(int), mm[f"pred_{l}"]) for l in labs]))}
    print("A13:", {k: round(v["c"], 4) for k, v in res["stage2"]["surgery"].items()}, flush=True)
    save("A13", res)

# ------------------------------------------------------------------ A18 random survival forest
if "A18" in TODO:
    from sksurv.ensemble import RandomSurvivalForest
    GRID = [dict(min_samples_leaf=l, max_features=f) for l in (20, 50, 100) for f in ("sqrt", 0.33)]
    res = {"grid": GRID, "n_estimators": 300}
    for o in args.rsf_outcomes.split(","):
        r = pd.Series(np.nan, index=raw.index); chosen = []
        for k, (tr, te) in designs.items():
            etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
            oktr, okte = np.isfinite(ttr) & (ttr > 0), np.isfinite(tte) & (tte > 0)
            Xtr, Xte = design(tr, P9 + C)[oktr], design(te, P9 + C)[okte]
            etr, ttr = etr[oktr], ttr[oktr]; ftr = tr["fold"].astype(int).to_numpy()[oktr]
            scores = []
            for gp in GRID:
                cs = []
                for i in sorted(set(ftr)):
                    a_, b_ = ftr != i, ftr == i
                    rsf = RandomSurvivalForest(n_estimators=300, random_state=42, n_jobs=8, **gp)
                    rsf.fit(Xtr[a_], Surv.from_arrays(etr[a_], ttr[a_]))
                    cs.append(cidx(etr[b_], ttr[b_], rsf.predict(Xtr[b_])))
                scores.append(float(np.mean(cs)))
            best = GRID[int(np.argmax(scores))]; chosen.append({"fold": k, "best": best, "inner_c": scores})
            rsf = RandomSurvivalForest(n_estimators=300, random_state=42, n_jobs=8, **best)
            rsf.fit(Xtr, Surv.from_arrays(etr, ttr))
            r.loc[te.index[okte]] = rsf.predict(Xte)
            print(f"A18 {o} fold {k}: best {best}", flush=True)
        ok, e, t, g, mod = arrays(o)
        rr = r[ok].to_numpy(); cox = oof[f"risk_{o}_combined9"].to_numpy()[ok]
        res[o] = {"rsf": cblock(e, t, rr, g), "cox": cblock(e, t, cox, g), "chosen": chosen,
                  "paired_rsf_minus_cox": paired_delta(e, t, rr, cox, g)}
        print(f"A18 {o}: RSF {res[o]['rsf']['c']:.4f} vs Cox {res[o]['cox']['c']:.4f}", flush=True)
    save("A18", res)


# ------------------------------------------------------------------ A19 alpha by inner CV
def alpha_inner_cv(cox, Xtr, etr, ttr, trdf):
    """choose the alpha of the training-set path that maximises pooled inner-CV C over the training folds."""
    ftr = trdf["fold"].astype(int).to_numpy(); alphas = cox.alphas_
    inner = np.full((len(etr), len(alphas)), np.nan)
    for i in sorted(set(ftr)):
        a_, b_ = ftr != i, ftr == i
        mu, sd = Xtr[a_].mean(0), Xtr[a_].std(0); sd[sd < 1e-8] = 1.0
        m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=alphas, max_iter=200)
        m.fit((Xtr[a_] - mu) / sd, Surv.from_arrays(etr[a_], ttr[a_]))
        Z = (Xtr[b_] - mu) / sd
        for ai, al in enumerate(m.alphas_):
            inner[b_, ai] = m.predict(Z, alpha=al)
    cs = [cidx(etr, ttr, inner[:, ai]) if np.isfinite(inner[:, ai]).all() else -1 for ai in range(len(alphas))]
    return int(np.argmax(cs))


if "A19" in TODO:
    res = {}
    for o in OUTCOMES:
        ok, e, t, g, _ = arrays(o)
        r_cv, _, nnz = nested_refit(P9 + C, o, alpha_fn=alpha_inner_cv)
        rcv = r_cv[ok].to_numpy(); rule = oof[f"risk_{o}_combined9"].to_numpy()[ok]
        res[o] = {"inner_cv": cblock(e, t, rcv, g), "nnz_per_fold": nnz, "fixed_rule": cblock(e, t, rule, g),
                  "paired_cv_minus_rule": paired_delta(e, t, rcv, rule, g)}
        print(f"A19 {o}: inner-CV alpha {res[o]['inner_cv']['c']:.4f} (nnz {nnz}) vs rule {res[o]['fixed_rule']['c']:.4f}", flush=True)
    save("A19", res)

# ------------------------------------------------------------------ A20 reporting facts
if "A20" in TODO:
    from lifelines import KaplanMeierFitter
    res = {"n": int(len(raw)), "patients": int(raw.patient_id.nunique())}
    for o in OUTCOMES:
        e, t = outcome_arrays(raw, o)
        rk = KaplanMeierFitter().fit(t, ~e)
        res[o] = {"events": int(e.sum()), "reverse_km_median_followup": float(rk.median_survival_time_),
                  "naive_median_followup": float(np.median(t)),
                  "epv_combined9_candidates": float(e.sum() / 22), "epv_imaging9": float(e.sum() / 9),
                  "epv_clinical": float(e.sum() / 13)}
    mt = pd.read_csv(f"{SYN}/data/v21_master_table.csv", usecols=["accession_number", "study_date"], dtype=str)
    sd_ = pd.to_datetime(raw.accession_number.map(dict(zip(mt.accession_number, mt.study_date))), errors="coerce")
    res["imaging_dates"] = {"min": str(sd_.min()), "max": str(sd_.max()), "n_dated": int(sd_.notna().sum())}
    print("A20:", json.dumps({o: round(res[o]["reverse_km_median_followup"], 2) for o in OUTCOMES}), res["imaging_dates"], flush=True)
    save("A20", res)
