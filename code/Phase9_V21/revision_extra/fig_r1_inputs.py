"""fig_r1_inputs.py - inputs for the R1 manuscript and supplement figures (28 Oct 2026). New outputs only.

Stage 2: the fully nested refit of cpu_extra4.py / cpu_analyses.py (A9, A10) for combined9 (P9 + 13 clinical) and
clinical, with each fold's Coxnet Breslow baseline evaluated exactly at 1, 3 and 5 years.
Stage 1: production seeds 42/43/44, confirmed-CD test split (as prod_seeds_eval.py): per-finding AUC with a
patient-clustered bootstrap CI (1,000 replicates).
Fig. 8: the five figure cases, with nested outer-fold Stage-1 probabilities, the nested OOF Cox risk, its cohort
tertile (A43 rule) and the nested 5-year risk.

Gates (abort before writing): refit risk = stored OOF risk (max |diff| < 1e-9) and C = stored; A9 slope, O/E and ICI
reproduced for all / MRE / CTE (< 1e-9); A10 5-year net benefit reproduced for clinical and combined9 (< 1e-9);
A43 tertile 5-year incidence reproduced (< 1e-9); per-finding AUC = heldout_full_prod_seeds.json (< 1e-12).

  CROHN_OUTCOMES_VERSION=v3 python revision_extra/fig_r1_inputs.py          (argus01, CPU)
Writes clean_cd/v3_outcomes/fig_r1/ (refuses if it exists); FIG_R1_TEST_DIR=<dir> writes there instead.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.metrics import roc_auc_score
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nested_full"))
from stage2_common import (SYN, OUT_DIR, COHORT, OUTCOMES_VERSION, LAB10, P10, P9, C, OUTCOMES, PRED_ROOT,  # noqa: E402
                           load_surv, design, outcome_arrays, cidx, nested_designs, oof_csv)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
assert OUTCOMES_VERSION == "v3" and COHORT in ("all", "labfix")
OUTD = os.environ.get("FIG_R1_TEST_DIR") or f"{OUT_DIR}/fig_r1"
if os.path.exists(OUTD) and os.listdir(OUTD):
    sys.exit(f"REFUSE: {OUTD} exists and is not empty")
HORIZONS = (1.0, 3.0, 5.0)
THR = np.round(np.arange(0.01, 0.51, 0.01), 2)
CENTRE = {"Centre A": "A", "Centre B": "B", "Centre C": "C"}
CASES = {"a": "ID_REDACTED_01", "b": "ID_REDACTED_03", "c": "ID_REDACTED_07", "d": "ID_REDACTED_10", "e": "ID_REDACTED_06"}


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def alpha_rule(cox, p):                                   # verbatim cpu_extra4.py / cpu_analyses.py
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    lo, hi = (5, 40) if p > 30 else (5, 15)
    cand = np.where((nnz >= lo) & (nnz <= hi))[0]
    return int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - (25 if p > 30 else 10))))


raw = load_surv().reset_index(drop=True)
designs = nested_designs(raw)
oof = pd.read_csv(oof_csv())
assert (oof.accession_number.astype(str).to_numpy() == raw.accession_number.to_numpy()).all()
REF = json.load(open(f"{OUT_DIR}/nested_full_img_stage2.json"))
A9 = json.load(open(f"{OUT_DIR}/nested_full_img_cpu_A9.json"))
A10 = json.load(open(f"{OUT_DIR}/nested_full_img_cpu_A10.json"))
A43 = json.load(open(f"{OUT_DIR}/revx_A43.json"))
PROD = json.load(open(f"{OUT_DIR}/heldout_full_prod_seeds.json"))
POS = {ix: i for i, ix in enumerate(raw.index)}


def nested_refit(cols, o):
    """cpu_extra4.nested_refit with the survival evaluated exactly at HORIZONS (as cpu_analyses A9)."""
    r = pd.Series(np.nan, index=raw.index)
    Hs = np.full((len(raw), len(HORIZONS)), np.nan)
    for k, (tr, te) in designs.items():
        etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
        oktr = np.isfinite(ttr) & (ttr > 0); okte = np.isfinite(tte) & (tte > 0)
        Xtr, Xte = design(tr, cols)[oktr], design(te, cols)[okte]
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
        cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200,
                                     fit_baseline_model=True)
        cox.fit((Xtr - mu) / sd, Surv.from_arrays(etr[oktr], ttr[oktr]))
        ai = alpha_rule(cox, Xtr.shape[1])
        Z = (Xte - mu) / sd
        r.loc[te.index[okte]] = cox.predict(Z, alpha=cox.alphas_[ai])
        for ix, fn in zip(te.index[okte], cox.predict_survival_function(Z, alpha=cox.alphas_[ai])):
            Hs[POS[ix]] = [fn(min(h, fn.x[-1])) for h in HORIZONS]
    return r, 1.0 - Hs                                    # risk = 1 - S(h)


def rcs_basis(x, knots):                                  # verbatim cpu_analyses.py
    k = np.asarray(knots); kk = len(k)
    def p3(v): return np.maximum(v, 0) ** 3
    cols = [x]
    for j in range(kk - 2):
        cols.append((p3(x - k[j]) - p3(x - k[-2]) * (k[-1] - k[j]) / (k[-1] - k[-2])
                     + p3(x - k[-1]) * (k[-2] - k[j]) / (k[-1] - k[-2])) / (k[-1] - k[0]) ** 2)
    return np.column_stack(cols)


def calib(e, t, pred5, lp, g, H=5.0):
    """cpu_analyses.calib, plus the flexible curve (sorted, thinned) and decile points for plotting."""
    df = pd.DataFrame({"T": t, "E": e.astype(int), "lp": lp, "g": g})
    slope = CoxPHFitter().fit(df[["T", "E", "lp", "g"]], "T", "E", cluster_col="g", robust=True)
    sl = float(slope.params_["lp"]); se = float(slope.standard_errors_["lp"])
    km5 = 1.0 - float(KaplanMeierFitter().fit(t, e).predict(H))
    p = np.clip(pred5, 1e-6, 1 - 1e-6); cll = np.log(-np.log(1 - p))
    B = rcs_basis(cll, np.percentile(cll, [10, 50, 90]))
    dfb = pd.DataFrame(B, columns=[f"b{i}" for i in range(B.shape[1])]); dfb["T"] = t; dfb["E"] = e.astype(int)
    # 11 Nov 2026: same convergence fallback as cpu_analyses.calib (needed to reproduce A9 in the enriched-primary run)
    from lifelines.exceptions import ConvergenceError
    try:
        cf = CoxPHFitter().fit(dfb, "T", "E")
    except ConvergenceError:
        try:
            cf = CoxPHFitter().fit(dfb, "T", "E", fit_options={"step_size": 0.25})
        except ConvergenceError:
            cf = CoxPHFitter(penalizer=1e-3).fit(dfb, "T", "E")
    obs = 1.0 - cf.predict_survival_function(dfb.drop(columns=["T", "E"]), times=[H]).to_numpy().ravel()
    err = np.abs(obs - p)
    o = np.argsort(p); keep = o[np.unique(np.linspace(0, len(o) - 1, 300).round().astype(int))]
    dec = pd.qcut(p, 10, labels=False, duplicates="drop")
    deciles = [{"pred": float(p[dec == d].mean()),
                "obs": float(1 - KaplanMeierFitter().fit(t[dec == d], e[dec == d]).predict(H)),
                "n": int((dec == d).sum())} for d in sorted(set(dec))]
    return {"n": int(len(e)), "events": int(e.sum()), "slope": sl, "slope_ci": [sl - 1.96 * se, sl + 1.96 * se],
            "mean_pred_5y": float(p.mean()), "km_obs_5y": km5, "o_over_e": km5 / float(p.mean()),
            "ici": float(err.mean()), "e50": float(np.median(err)), "e90": float(np.percentile(err, 90)),
            "curve_pred": p[keep].tolist(), "curve_obs": obs[keep].tolist(), "deciles": deciles,
            "pred_quantiles": np.percentile(p, [1, 5, 25, 50, 75, 95, 99]).tolist()}


def dca(e, t, pred, thr, H):                              # cpu_analyses.dca with the horizon as a parameter
    n = len(e); out = []
    all_risk = 1.0 - float(KaplanMeierFitter().fit(t, e).predict(H))
    for pt in thr:
        tr = pred >= pt; nt = int(tr.sum())
        if nt < 10:
            nb = 0.0
        else:
            pk = 1.0 - float(KaplanMeierFitter().fit(t[tr], e[tr]).predict(H))
            nb = (pk * nt - (1 - pk) * nt * pt / (1 - pt)) / n
        out.append(nb)
    return out, [all_risk - (1 - all_risk) * pt / (1 - pt) for pt in thr]


res = {"config": {"outcomes_version": OUTCOMES_VERSION, "design": "fully nested (nested_full_stage2.py)",
                  "features": ({"combined9": "9 shared findings + 13 clinical", "clinical": "13 clinical"} if len(C) == 13 else
                               {"combined9": f"9 shared findings + {len(C)} clinical / laboratory / medication columns",
                                "clinical": f"{len(C)} clinical / laboratory / medication columns"}),
                  "horizon_rule": "each fold's Coxnet Breslow survival evaluated exactly at 1/3/5 y",
                  "centre_codes": CENTRE, "thresholds": THR.tolist()},
       "stage2": {}, "stage1": {}, "gates": {}}
pid = raw.patient_id.astype(str).to_numpy()
mod_all = raw.modality.to_numpy()
cen_all = raw.center.astype(str).map(CENTRE).to_numpy()
per_exam = pd.DataFrame({"modality": mod_all, "centre": cen_all})
risk5_c9 = {}

# ------------------------------------------------------------------ Stage 2
for o in OUTCOMES:
    e_all, t_all = outcome_arrays(raw, o)
    ok = np.isfinite(t_all) & (t_all > 0)
    e, t, g, mod = e_all[ok], t_all[ok], pid[ok], mod_all[ok]
    r9, P9h = nested_refit(P9 + C, o)
    rc, PCh = nested_refit(C, o)
    stored = oof[f"risk_{o}_combined9"].to_numpy()
    d = float(np.nanmax(np.abs(r9.to_numpy()[ok] - stored[ok])))
    c = cidx(e, t, r9.to_numpy()[ok])
    assert d < 1e-9 and abs(c - REF[o]["combined9"]["pooled"]) < 1e-9, (o, d, c)
    cc = cidx(e, t, rc.to_numpy()[ok])
    assert abs(cc - REF[o]["clinical"]["pooled"]) < 1e-9, (o, "clinical", cc, REF[o]["clinical"]["pooled"])
    lp, p5 = r9.to_numpy()[ok], P9h[ok, 2]
    cal = {"all": calib(e, t, p5, lp, g)}
    for m in ("mr", "ct"):
        s = mod == m; cal[m] = calib(e[s], t[s], p5[s], lp[s], g[s])
    for key in ("all", "mr", "ct"):
        for f in ("slope", "o_over_e", "ici"):
            assert abs(cal[key][f] - A9[o][key][f]) < 1e-9, (o, key, f, cal[key][f], A9[o][key][f])
    dc = {}
    for hi, H in enumerate(HORIZONS):
        nb9, ta = dca(e, t, P9h[ok, hi], THR, H)
        nbc, _ = dca(e, t, PCh[ok, hi], THR, H)
        dc[f"{H:.0f}y"] = {"combined9": nb9, "clinical": nbc, "treat_all": ta,
                           "km_incidence": float(1 - KaplanMeierFitter().fit(t, e).predict(H))}
    for fs in ("combined9", "clinical", "treat_all"):
        dd = np.max(np.abs(np.array(dc["5y"][fs]) - np.array(A10[o]["all"][fs])))
        assert dd < 1e-9, (o, "A10", fs, dd)
    grp = pd.qcut(stored[ok], 3, labels=["LOW", "MEDIUM", "HIGH"]).astype(str)
    for gname, a43n in (("LOW", "low"), ("MEDIUM", "mid"), ("HIGH", "high")):
        inc = float(1 - KaplanMeierFitter().fit(t[grp == gname], e[grp == gname]).predict(5.0))
        assert abs(inc - A43[o]["km_5y_incidence"][a43n]) < 1e-9, (o, gname, inc)
    res["stage2"][o] = {"calibration_5y": cal, "dca": dc, "n": int(ok.sum()), "events": int(e.sum()),
                        "c_combined9": c, "c_clinical": cc}
    res["gates"][o] = {"max_abs_risk_diff": d, "c_combined9": c, "A9_A10_A43": "reproduced"}
    col = np.full(len(raw), np.nan); col[ok] = e; per_exam[f"e_{o}"] = col
    col = np.full(len(raw), np.nan); col[ok] = t; per_exam[f"t_{o}"] = col
    col = np.full(len(raw), np.nan); col[ok] = stored[ok]; per_exam[f"risk_{o}"] = col
    col = np.full(len(raw), np.nan); col[ok] = P9h[ok, 2]; per_exam[f"p5_{o}"] = col
    tcol = np.array([""] * len(raw), dtype=object); tcol[ok] = grp; per_exam[f"tertile_{o}"] = tcol
    risk5_c9[o] = (ok, P9h[:, 2])
    print(f"stage2 {o}: gates pass (risk diff {d:.1e}, C {c:.4f}, clinical {cc:.4f}); "
          f"ICI {cal['all']['ici']:.4f} slope {cal['all']['slope']:.3f}")

# ------------------------------------------------------------------ Stage 1, production seeds, CD test split
split_te = pd.read_csv(f"{SYN}/data_clean_cd/test.csv", low_memory=False)
split_te["accession_number"] = norm(split_te.accession_number)
PRED_H = f"{SYN}/predictions/heldout_full_img/prod"
for sd_ in (42, 43, 44):
    P = pd.concat([pd.read_csv(f"{PRED_H}/seed_{sd_}_test_{m}.csv") for m in ("mr", "ct")])
    P["accession_number"] = norm(P.accession_number)
    te = split_te.merge(P[["accession_number"] + P10], on="accession_number", validate="one_to_one")
    te = te[te.IBD_subtype.astype(str).str.upper() == "CD"]
    res["stage1"][str(sd_)] = {}
    for m in ("mr", "ct"):
        tm = te[te.modality == m].reset_index(drop=True)
        labs = [l for l in LAB10 if not (m == "ct" and l == "ileum_dwi")]
        g = tm.patient_id.astype(str).to_numpy(); u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}
        rng = np.random.RandomState(42)
        draws = [np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)]) for _ in range(1000)]
        out = {"n": int(len(tm))}
        for l in labs:
            y, s = tm[l].astype(int).to_numpy(), tm[f"pred_{l}"].to_numpy()
            auc = roc_auc_score(y, s)
            ref = PROD["per_seed"][str(sd_)]["detection"]["CD"][m]["per_label"][l]["auc"]
            assert abs(auc - ref) < 1e-12, (sd_, m, l, auc, ref)
            bs = [roc_auc_score(y[k], s[k]) for k in draws if len(np.unique(y[k])) > 1]
            out[l] = {"auc": float(auc), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "n_pos": int(y.sum()), "n_boot_valid": len(bs)}
        res["stage1"][str(sd_)][m] = out
    print(f"stage1 seed {sd_}: AUC gates pass")

# ------------------------------------------------------------------ Fig. 8 cases (nested)
outer = pd.concat([pd.read_csv(f"{PRED_ROOT}/outer_{k}/outer_{m}.csv").assign(outer_fold=k)
                   for k in range(5) for m in ("mr", "ct")])
outer["accession_number"] = norm(outer.accession_number)
assert outer.accession_number.is_unique
acc_raw = norm(raw.accession_number).to_numpy()
cases = {}
for tag, acc in CASES.items():
    i = int(np.where(acc_raw == acc)[0][0])
    row = outer[outer.accession_number == acc].iloc[0]
    rec = {"accession": acc, "modality": mod_all[i], "centre": cen_all[i], "outer_fold": int(row.outer_fold),
           "probs_nested": {l: float(row[f"pred_{l}"]) for l in LAB10}}
    for o in OUTCOMES:
        ok, p5 = risk5_c9[o]
        e_all, t_all = outcome_arrays(raw, o)
        rec[o] = {"event": bool(e_all[i]), "time": float(t_all[i]), "risk": float(per_exam[f"risk_{o}"][i]),
                  "tertile": per_exam[f"tertile_{o}"][i], "risk_5y": float(p5[i]) if ok[i] else None}
    cases[tag] = rec
    print(f"case {tag}: {rec['modality']} surgery tertile {rec['surgery']['tertile']} "
          f"5y {rec['surgery']['risk_5y']:.3f} event {rec['surgery']['event']} t {rec['surgery']['time']:.2f}")

os.makedirs(OUTD, exist_ok=True)
json.dump(res, open(f"{OUTD}/fig_r1_inputs.json", "w"), indent=1, default=float)
per_exam.to_csv(f"{OUTD}/per_exam.csv", index=False)
json.dump(cases, open(f"{OUTD}/cases_fig8.json", "w"), indent=1, default=float)
print("WROTE", OUTD, sorted(os.listdir(OUTD)))
