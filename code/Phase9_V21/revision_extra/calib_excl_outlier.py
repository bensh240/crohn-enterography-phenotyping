"""calib_excl_outlier.py (11 Nov 2026) - calibration of the enriched primary model WITHOUT the one examination whose
calprotectin value is a recording error (accession ID_REDACTED_04, centre B MRE: median / max 2.6e6 / 5.3e6, cohort 99.9th
percentile about 7,000; it gets a biologic-switch linear predictor of 290).
Evaluation-only exclusion: every model is fitted exactly as in the stored run (nested_refit(baseline=True) of
cpu_analyses.py, same designs, same alpha rule); the examination is only left out when calibration is computed.
(1) Gate: with the examination kept, slope / O-E / ICI equal nested_full_img_cpu_A9.json (< 1e-9).
(2) Without it: slope (robust CI), O/E, ICI + patient-clustered bootstrap CI of the ICI (1,000 resamples, RandomState(42)
    per group; the kept version gets the same bootstrap for comparison), for the groups that contain it: all, MRE, centre B MRE.
    Bootstrap for biologic only (the outcome it distorts); point estimates for surgery and steroid dependence.
(3) Centre-B-withheld and 3T-withheld analyses (the examination is in the withheld group): Stage-2 Cox re-fitted as in
    heldout_stage2.py (gate: C and nnz equal the stored JSON), then C with and without the examination.
Read-only on all inputs; writes OUT_DIR/revx_calib_excl_outlier.json (refuses to overwrite).
  S2_PRIMARY=enriched CROHN_COHORT=labfix CROHN_OUTCOMES_VERSION=v3 python revision_extra/calib_excl_outlier.py
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv

sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
from stage2_common import (SYN, OUT_DIR, COHORT, S2_PRIMARY, LAB10, P9, C, OUTCOMES, load_surv, design, outcome_arrays,  # noqa: E402
                           fit_predict, cidx, boot_ci, nested_designs)

warnings.filterwarnings("ignore")
assert S2_PRIMARY == "enriched" and COHORT == "labfix" and len(C) == 109
OUT = f"{OUT_DIR}/revx_calib_excl_outlier.json"
if os.path.exists(OUT):
    sys.exit(f"REFUSE: {OUT} exists")
BAD, H5, NB = "ID_REDACTED_04", 5.0, 1000
norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
raw = load_surv().reset_index(drop=True)
raw["acc"] = norm(raw.accession_number)
assert int((raw.acc == BAD).sum()) == 1
designs = nested_designs(raw)
A9 = json.load(open(f"{OUT_DIR}/nested_full_img_cpu_A9.json"))


def alpha_rule(cox, p):
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    lo, hi = (5, 40) if p > 30 else (5, 15)
    cand = np.where((nnz >= lo) & (nnz <= hi))[0]
    return int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - (25 if p > 30 else 10))))


def refit5(cols, o):          # = cpu_analyses.nested_refit(baseline=True)
    r = pd.Series(np.nan, index=raw.index); p5 = pd.Series(np.nan, index=raw.index)
    for k, (tr, te) in designs.items():
        etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
        oktr = np.isfinite(ttr) & (ttr > 0); okte = np.isfinite(tte) & (tte > 0)
        Xtr, Xte = design(tr, cols)[oktr], design(te, cols)[okte]
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
        cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200, fit_baseline_model=True)
        cox.fit((Xtr - mu) / sd, Surv.from_arrays(etr[oktr], ttr[oktr]))
        ai = alpha_rule(cox, Xtr.shape[1]); Z = (Xte - mu) / sd
        r.loc[te.index[okte]] = cox.predict(Z, alpha=cox.alphas_[ai])
        fns = cox.predict_survival_function(Z, alpha=cox.alphas_[ai])
        p5.loc[te.index[okte]] = [1.0 - float(fn(min(H5, fn.x[-1]))) for fn in fns]
    return r, p5


def rcs_basis(x, knots):
    k = np.asarray(knots); kk = len(k)
    def p3(v): return np.maximum(v, 0) ** 3
    cols = [x]
    for j in range(kk - 2):
        cols.append((p3(x - k[j]) - p3(x - k[-2]) * (k[-1] - k[j]) / (k[-1] - k[-2])
                     + p3(x - k[-1]) * (k[-2] - k[j]) / (k[-1] - k[-2])) / (k[-1] - k[0]) ** 2)
    return np.column_stack(cols)


def flex(e, t, pred5, fallback=True):
    """flexible-calibration step of cpu_analyses.calib -> (ICI, E50, E90, fit mode)."""
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError
    p = np.clip(pred5, 1e-6, 1 - 1e-6); cll = np.log(-np.log(1 - p))
    B = rcs_basis(cll, np.percentile(cll, [10, 50, 90]))
    dfb = pd.DataFrame(B, columns=[f"b{i}" for i in range(B.shape[1])]); dfb["T"] = t; dfb["E"] = e.astype(int)
    mode = "default"
    try:
        cf = CoxPHFitter().fit(dfb, "T", "E")
    except ConvergenceError:
        if not fallback:
            raise
        try:
            cf = CoxPHFitter().fit(dfb, "T", "E", fit_options={"step_size": 0.25}); mode = "step_size 0.25"
        except ConvergenceError:
            cf = CoxPHFitter(penalizer=1e-3).fit(dfb, "T", "E"); mode = "ridge penalizer 1e-3"
    obs = 1.0 - cf.predict_survival_function(dfb.drop(columns=["T", "E"]), times=[H5]).to_numpy().ravel()
    err = np.abs(obs - p)
    return float(err.mean()), float(np.median(err)), float(np.percentile(err, 90)), mode


def calib(e, t, pred5, lp, g):
    from lifelines import CoxPHFitter, KaplanMeierFitter
    df = pd.DataFrame({"T": t, "E": e.astype(int), "lp": lp, "g": g})
    slope = CoxPHFitter().fit(df[["T", "E", "lp", "g"]], "T", "E", cluster_col="g", robust=True)
    sl = float(slope.params_["lp"]); se = float(slope.standard_errors_["lp"])
    km5 = 1.0 - float(KaplanMeierFitter().fit(t, e).predict(H5))
    p = np.clip(pred5, 1e-6, 1 - 1e-6)
    ici, e50, e90, mode = flex(e, t, pred5)
    return {"n": int(len(e)), "events": int(e.sum()), "slope": sl, "slope_ci": [sl - 1.96 * se, sl + 1.96 * se],
            "mean_pred_5y": float(p.mean()), "km_obs_5y": km5, "o_over_e": km5 / float(p.mean()), "ici": ici, "e50": e50, "e90": e90,
            "lp_max": float(lp.max()), "pred5_max": float(p.max()), **({} if mode == "default" else {"flexible_fit": mode})}


def ici_boot(e, t, pred5, g, mode):
    u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}
    rng = np.random.RandomState(42); b = []
    for _ in range(NB):
        kk = np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)])
        if e[kk].sum() < 5:
            continue
        try:
            b.append(flex(e[kk], t[kk], pred5[kk], fallback=(mode != "default"))[0])
        except Exception:
            pass
    return {"ici_ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "n_boot": len(b)}


res = {"config": {"cohort": COHORT, "primary": S2_PRIMARY, "excluded_accession": BAD, "exclusion": "evaluation only; models as stored",
                  "bootstrap": "patient-clustered, 1000 resamples, RandomState(42) per group"}, "nested": {}, "withheld": {}}
jobs = []
for o in OUTCOMES:
    r, p5 = refit5(P9 + C, o)
    e, t = outcome_arrays(raw, o); ok = np.isfinite(t) & (t > 0)
    e, t, lp, pred5 = e[ok], t[ok], r[ok].to_numpy(), p5[ok].to_numpy()
    g = raw.patient_id.astype(str).to_numpy()[ok]; mod = raw.modality.to_numpy()[ok]; cen = raw.center.astype(str).to_numpy()[ok]
    keep = (raw.acc != BAD).to_numpy()[ok]
    groups = {"all": np.ones(len(e), bool), "mr": mod == "mr", "centreB_mr": (cen == "Centre B") & (mod == "mr")}
    res["nested"][o] = {}
    for name, s in groups.items():
        kept = calib(e[s], t[s], pred5[s], lp[s], g[s])
        ref = A9[o][name]
        for key in ("slope", "o_over_e", "ici"):
            assert abs(kept[key] - ref[key]) < 1e-9, (o, name, key, kept[key], ref[key])          # gate
        s2 = s & keep
        assert s.sum() - s2.sum() == 1
        excl = calib(e[s2], t[s2], pred5[s2], lp[s2], g[s2])
        res["nested"][o][name] = {"with_examination": kept, "without_examination": excl,
                                  "c_with": cidx(e[s], t[s], lp[s]), "c_without": cidx(e[s2], t[s2], lp[s2])}
        print(f"{o:8s} {name:8s} kept: slope {kept['slope']:.3f} O/E {kept['o_over_e']:.3f} ICI {kept['ici']:.4f} | without: slope "
              f"{excl['slope']:.3f} [{excl['slope_ci'][0]:.3f}, {excl['slope_ci'][1]:.3f}] O/E {excl['o_over_e']:.3f} ICI {excl['ici']:.4f} "
              f"max 5y risk {excl['pred5_max']:.3f}", flush=True)
        if o == "biologic":
            jobs += [(o, name, "with_examination", e[s], t[s], pred5[s], g[s], kept.get("flexible_fit", "default")),
                     (o, name, "without_examination", e[s2], t[s2], pred5[s2], g[s2], excl.get("flexible_fit", "default"))]
out = Parallel(n_jobs=min(len(jobs), 6))(delayed(ici_boot)(j[3], j[4], j[5], j[6], j[7]) for j in jobs)
for j, b in zip(jobs, out):
    res["nested"][j[0]][j[1]][j[2]].update(b)
    print(f"{j[0]} {j[1]} {j[2]}: ICI {res['nested'][j[0]][j[1]][j[2]]['ici']:.4f} {np.round(b['ici_ci'], 4).tolist()} n_boot {b['n_boot']}", flush=True)

# (3) withheld analyses that have the examination in the withheld group
P10 = [f"pred_{x}" for x in LAB10]
for EXP in ("loco_B", "out_3T"):
    HOLD, PRED = f"{SYN}/data_heldout_full/{EXP}", f"{SYN}/predictions/heldout_full_img/{EXP}"
    REF = json.load(open(f"{OUT_DIR}/heldout_full_{EXP}.json"))

    def preds(role):
        v = pd.concat([d for d in (pd.read_csv(f"{PRED}/{role}_{m}.csv") for m in ("mr", "ct")) if len(d)])
        v["accession_number"] = norm(v.accession_number)
        assert v.accession_number.is_unique
        return v[["accession_number"] + P10]

    G = set(norm(pd.read_csv(f"{HOLD}/heldout.csv", dtype=str).accession_number))
    EXCL = set(norm(pd.read_csv(f"{HOLD}/excluded.csv", dtype=str).accession_number))
    assert BAD in G
    rw = raw.copy(); rw["accession_number"] = rw.acc
    rw["grp"] = np.where(rw.acc.isin(G), "G", np.where(rw.acc.isin(EXCL), "excl", "pool"))
    fold = rw["fold"].astype(int)
    tr = pd.concat([rw[(rw.grp == "pool") & (fold == j)].merge(preds(f"inner_{j}"), on="accession_number", how="left",
                    validate="one_to_one").set_axis(rw.index[(rw.grp == "pool") & (fold == j)]) for j in range(5)])
    te = rw[rw.grp == "G"].merge(preds("outer"), on="accession_number", how="left", validate="one_to_one").set_axis(rw.index[rw.grp == "G"])
    res["withheld"][EXP] = {}
    for o in OUTCOMES:
        etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
        oktr, okte = np.isfinite(ttr) & (ttr > 0), np.isfinite(tte) & (tte > 0)
        gl = te[okte].patient_id.astype(str).to_numpy(); keep = (te[okte].acc != BAD).to_numpy()
        d = {}
        for fs, cols in (("combined9", P9 + C), ("clinical", C)):
            rl, nz, _ = fit_predict(design(tr, cols)[oktr], etr[oktr], ttr[oktr], design(te, cols)[okte])
            c = cidx(ete[okte], tte[okte], rl)
            assert abs(c - REF[o][fs]["pooled"]) < 1e-9 and nz == REF[o][fs]["nnz"], (EXP, o, fs, c, REF[o][fs]["pooled"])   # gate
            d[fs] = {"c_with": c, "ci_with": boot_ci(ete[okte], tte[okte], rl, gl),
                     "c_without": cidx(ete[okte][keep], tte[okte][keep], rl[keep]),
                     "ci_without": boot_ci(ete[okte][keep], tte[okte][keep], rl[keep], gl[keep]),
                     "risk_of_examination": float(rl[~keep][0]), "risk_max_others": float(rl[keep].max()), "n": int(okte.sum()), "events": int(ete[okte].sum())}
            print(f"{EXP} {o:8s} {fs:9s} C with {c:.4f} without {d[fs]['c_without']:.4f} | risk of the examination {d[fs]['risk_of_examination']:.2f} "
                  f"(max of the others {d[fs]['risk_max_others']:.2f})", flush=True)
        res["withheld"][EXP][o] = d
json.dump(res, open(OUT, "x"), indent=1, default=float)
print("WROTE", OUT)
