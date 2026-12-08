"""cpu_extra.py - CPU analyses for the npj DM revision that cpu_analyses.py does not cover. Same nested design
(stage2_common.nested_designs: Cox fit on inner cross-fitted features of folds != k, scored on outer model k's
features), outcomes v3, patient-clustered bootstrap. Nothing is tuned on a test fold.

  A7   (R3.6)  report-derived labels vs image-model probabilities vs both, same Stage-2 recipe and folds:
               report9 / imaging9 / report9+imaging9, each without and with the 13 clinical inputs; paired deltas.
               The report labels are fixed per study (MRE: earlier extraction run, CTE: HSMP-BERT; see Methods).
  A12PR (R4.5) precision-recall on the production TEST split for the 3 production seeds (new recipe):
               average precision per finding with positive counts, prevalence and patient-clustered CI, PR curve points.
  A21  (R4.8)  time-varying effect of the fistula probability on surgery: lifelines Cox (L2 0.01, standardised on the
               training rows) with PH vs a step change of the fistula coefficient at 1 y (primary) and 2 y; per outer
               fold coefficients, PH test on the training rows, out-of-fold 5-y absolute risk (own Breslow baseline),
               C, O/E and ICI at 5 y, and the size of the change in individual 5-y risk.
  A22  (R4.7)  TabFM horizon counts in the nested design: usable rows, positives, context rows after the 768/192 cap.

  CROHN_OUTCOMES_VERSION=v3 python revision_extra/cpu_extra.py [--only A7,A12PR,A21,A22]      (Argus01/02, CPU)
Writes clean_cd/v3_outcomes/revx_<A>.json (refuses to overwrite unless NFULL_OVERWRITE=1).
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

PH9 = "/path/to/code/Phase9_V21"
sys.path.insert(0, f"{PH9}/nested_full")
from stage2_common import (SYN, OUT_DIR, OUTCOMES_VERSION, COHORT, LAB10, LAB9, P10, P9, C, OUTCOMES,  # noqa: E402
                           load_surv, design, outcome_arrays, fit_predict, cidx, boot_ci, paired_delta, nested_designs)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--only", default="A7,A12PR,A21,A22")
ap.add_argument("--out-dir", default=OUT_DIR)
a = ap.parse_args()
TODO = a.only.split(",")


def out_path(x):
    return f"{a.out_dir}/revx_{x}.json"


for x in TODO:
    if os.path.exists(out_path(x)) and os.environ.get("NFULL_OVERWRITE") != "1":
        sys.exit(f"REFUSE: {out_path(x)} exists")
meta = {"outcomes_version": OUTCOMES_VERSION, "cohort": COHORT}


def save(x, obj):
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump({"config": meta, **obj}, open(out_path(x), "w"), indent=2, default=float)
    print(f"WROTE {x} -> {out_path(x)}", flush=True)


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


NEED_NESTED = any(x in TODO for x in ("A7", "A21", "A22"))
if NEED_NESTED:
    raw = load_surv().reset_index(drop=True)
    designs = nested_designs(raw)


def arrays(o, rows=None):
    e, t = outcome_arrays(raw, o)
    ok = np.isfinite(t) & (t > 0)
    if rows is not None:
        ok &= rows.to_numpy()
    return ok, e[ok], t[ok], raw.patient_id.astype(str).to_numpy()[ok], raw.modality.to_numpy()[ok]


def nested_oof(cols, o):
    """OOF risk over raw rows with the production Stage-2 recipe (fit_predict) inside the nested design."""
    r = pd.Series(np.nan, index=raw.index); nnz = []
    for k, (tr, te) in designs.items():
        etr, ttr = outcome_arrays(tr, o); _, tte = outcome_arrays(te, o)
        oktr, okte = np.isfinite(ttr) & (ttr > 0), np.isfinite(tte) & (tte > 0)
        pr, nz, _ = fit_predict(design(tr, cols)[oktr], etr[oktr], ttr[oktr], design(te, cols)[okte])
        r.loc[te.index[okte]] = pr; nnz.append(nz)
    return r, nnz


def cblock(e, t, r, g):
    return {"n": int(len(e)), "events": int(e.sum()), "c": cidx(e, t, r), "ci": boot_ci(e, t, r, g)}


# ------------------------------------------------------------------ A7 report labels vs image probabilities
if "A7" in TODO:
    lab_na = {l: int(pd.to_numeric(raw[l], errors="coerce").isna().sum()) for l in LAB9}
    res = {"label_missing_per_finding": lab_na, "label_source": "report-derived labels of the survival table (MRE earlier "
           "extraction run, CTE HSMP-BERT), NaN -> 0 as every Stage-2 input"}
    FS = (("report9", LAB9), ("imaging9", P9), ("report9_imaging9", LAB9 + P9),
          ("clinical", C), ("report9_clin", LAB9 + C), ("imaging9_clin", P9 + C), ("report9_imaging9_clin", LAB9 + P9 + C))
    for o in OUTCOMES:
        ok, e, t, g, mod = arrays(o)
        rk = {}
        for fs, cols in FS:
            rr, nnz = nested_oof(cols, o)
            rk[fs] = rr[ok].to_numpy()
        d = {fs: {**cblock(e, t, rk[fs], g),
                  **{m: {"n": int((mod == m).sum()), "events": int(e[mod == m].sum()),
                         "c": cidx(e[mod == m], t[mod == m], rk[fs][mod == m])} for m in ("mr", "ct")}} for fs, _ in FS}
        d["paired"] = {}
        for x_, y_ in (("imaging9", "report9"), ("report9_imaging9", "report9"), ("report9_imaging9", "imaging9"),
                       ("imaging9_clin", "report9_clin"), ("report9_imaging9_clin", "report9_clin"),
                       ("report9_imaging9_clin", "imaging9_clin"), ("report9_clin", "clinical")):
            d["paired"][f"{x_}_minus_{y_}"] = {"all": paired_delta(e, t, rk[x_], rk[y_], g)}
            for m in ("mr", "ct"):
                s = mod == m
                d["paired"][f"{x_}_minus_{y_}"][m] = paired_delta(e[s], t[s], rk[x_][s], rk[y_][s], g[s])
        res[o] = d
        print(f"A7 {o}: report9 {d['report9']['c']:.4f} imaging9 {d['imaging9']['c']:.4f} both {d['report9_imaging9']['c']:.4f} | "
              f"+clin: {d['report9_clin']['c']:.4f} / {d['imaging9_clin']['c']:.4f} / {d['report9_imaging9_clin']['c']:.4f}", flush=True)
    save("A7", res)

# ------------------------------------------------------------------ A12PR precision-recall, production seeds
if "A12PR" in TODO:
    from sklearn.metrics import average_precision_score, precision_recall_curve
    PROD = f"{SYN}/predictions/heldout_full_img/prod"
    test = pd.read_csv(f"{SYN}/data_clean_cd/test.csv", low_memory=False)
    test["accession_number"] = norm(test.accession_number)
    res = {"population": "production test split (all studies; confirmed CD)", "seeds": [42, 43, 44], "per_seed": {}}
    for sd in (42, 43, 44):
        P = pd.concat([pd.read_csv(f"{PROD}/seed_{sd}_test_{m}.csv") for m in ("mr", "ct")])
        P["accession_number"] = norm(P.accession_number)
        te0 = test.merge(P[["accession_number"] + P10], on="accession_number", validate="one_to_one")
        assert len(te0) == len(test)
        r = {}
        for pop in ("all", "CD"):
            te = te0 if pop == "all" else te0[te0.IBD_subtype.astype(str).str.upper() == "CD"]
            for mod in ("mr", "ct"):
                tm = te[te.modality == mod]
                g = tm.patient_id.astype(str).to_numpy(); u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}
                blk = {"n": int(len(tm))}
                for l in [l for l in LAB10 if not (mod == "ct" and l == "ileum_dwi")]:
                    y = tm[l].astype(int).to_numpy(); p = tm[f"pred_{l}"].to_numpy()
                    if y.min() == y.max():
                        continue
                    rng = np.random.RandomState(42); bs = []
                    for _ in range(1000):
                        kk = np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)])
                        if y[kk].min() < y[kk].max():
                            bs.append(average_precision_score(y[kk], p[kk]))
                    pr, rc, _ = precision_recall_curve(y, p)
                    pick = np.unique(np.linspace(0, len(pr) - 1, min(60, len(pr))).round().astype(int))
                    blk[l] = {"n_pos": int(y.sum()), "prevalence": float(y.mean()), "ap": float(average_precision_score(y, p)),
                              "ap_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                              "curve_precision": pr[pick].tolist(), "curve_recall": rc[pick].tolist()}
                r[f"{pop}_{mod}"] = blk
        res["per_seed"][sd] = r
        print(f"A12PR seed {sd}: CD MR fistula AP {r['CD_mr']['ileum_fistula']['ap']:.3f} (prev {r['CD_mr']['ileum_fistula']['prevalence']:.3f})", flush=True)
    res["across_seeds_ap"] = {}
    for key in res["per_seed"][42]:
        for l, v in res["per_seed"][42][key].items():
            if isinstance(v, dict):
                vals = [res["per_seed"][s][key][l]["ap"] for s in (42, 43, 44)]
                res["across_seeds_ap"][f"{key}|{l}"] = {"values": vals, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                                                        "n_pos": v["n_pos"], "prevalence": v["prevalence"]}
    save("A12PR", res)


# ------------------------------------------------------------------ A21 time-varying fistula effect (surgery)
def breslow_risk(beta_ph, Z_tr, start, stop, ev, late_tr, gamma, Z_te, fist_te, cut, h):
    """Breslow baseline from training episodes (start, stop], linear predictor z.beta + gamma*fist*I(late);
    returns 5-y (h) risk for test rows: H = H0(<=min(cut,h)) e^{z b} + (H0(h) - H0(cut)) e^{z b + g f}."""
    lp_tr = Z_tr @ beta_ph + (gamma * late_tr if gamma is not None else 0.0)
    w = np.exp(lp_tr - lp_tr.max())
    times = np.unique(stop[ev == 1]); dH = []
    for tau in times:
        at = (start < tau) & (stop >= tau)
        dH.append(((stop == tau) & (ev == 1)).sum() / w[at].sum())
    dH = np.array(dH) / np.exp(lp_tr.max())
    H0 = lambda x: float(dH[times <= x].sum())  # noqa: E731
    lp_te = Z_te @ beta_ph
    if gamma is None:
        return 1.0 - np.exp(-H0(h) * np.exp(lp_te))
    c = min(cut, h)
    return 1.0 - np.exp(-(H0(c) * np.exp(lp_te) + max(0.0, H0(h) - H0(c)) * np.exp(lp_te + gamma * fist_te)))


def calib5(e, t, pred5, h=5.0):
    from lifelines import CoxPHFitter, KaplanMeierFitter
    km = 1.0 - float(KaplanMeierFitter().fit(t, e).predict(h))
    p = np.clip(pred5, 1e-6, 1 - 1e-6); cll = np.log(-np.log(1 - p))
    k = np.percentile(cll, [10, 50, 90])
    p3 = lambda v: np.maximum(v, 0) ** 3  # noqa: E731
    b1 = (p3(cll - k[0]) - p3(cll - k[1]) * (k[2] - k[0]) / (k[2] - k[1]) + p3(cll - k[2]) * (k[1] - k[0]) / (k[2] - k[1])) / (k[2] - k[0]) ** 2
    df = pd.DataFrame({"b0": cll, "b1": b1, "T": t, "E": e.astype(int)})
    cf = CoxPHFitter().fit(df, "T", "E")
    obs = 1.0 - cf.predict_survival_function(df[["b0", "b1"]], times=[h]).to_numpy().ravel()
    err = np.abs(obs - p)
    return {"mean_pred_5y": float(p.mean()), "km_obs_5y": km, "o_over_e": km / float(p.mean()),
            "ici": float(err.mean()), "e90": float(np.percentile(err, 90))}


if "A21" in TODO:
    from lifelines import CoxPHFitter, CoxTimeVaryingFitter
    from lifelines.statistics import proportional_hazard_test
    o, H, PEN = "surgery", 5.0, 0.01
    from lifelines.exceptions import ConvergenceError

    def _fb(fit):
        """11 Nov 2026 (enriched-primary run). The script silences warnings, so a fit that stops without converging
        (lifelines only WARNS "failed to converge sufficiently") used to pass unnoticed: in the first enriched run the
        PH model of fold 3 came back unconverged (fistula beta 0.0003, pooled C 0.598). Now a ConvergenceError or such
        a warning makes the same fit repeat with a smaller Newton step and more steps; the option used is recorded."""
        import warnings as _w
        from lifelines.exceptions import ConvergenceWarning
        for opt in (None, {"step_size": 0.25, "max_steps": 2000}, {"step_size": 0.1, "max_steps": 10000}):
            try:
                with _w.catch_warnings(record=True) as rec:
                    _w.simplefilter("always")
                    m = fit() if opt is None else fit(fit_options=opt)
            except ConvergenceError:
                continue
            if any(issubclass(x.category, ConvergenceWarning) and ("failed to converge" in str(x.message) or
                                                                  "suspiciously close" in str(x.message)) for x in rec):
                continue
            return m, ("default" if opt is None else f"step_size {opt['step_size']}, max_steps {opt['max_steps']}")
        raise ConvergenceError("A21: no convergence with the default Newton step, 0.25 or 0.1")
    cols = P9 + C
    fi = cols.index("pred_ileum_fistula")
    names = [f"x{i}" for i in range(len(cols))]
    res = {"outcome": o, "features": ("combined9 (P9 + 13 clinical)" if len(C) == 13 else
                        f"combined9 (P9 + {len(C)} clinical, laboratory and medication columns)"), "penalizer_l2": PEN, "horizon": H, "cuts": [1.0, 2.0]}
    ok, e, t, g, mod = arrays(o)
    oof = {"ph": pd.Series(np.nan, index=raw.index), "tv1": pd.Series(np.nan, index=raw.index), "tv2": pd.Series(np.nan, index=raw.index)}
    folds = []
    for k, (tr, te) in designs.items():
        etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
        oktr, okte = np.isfinite(ttr) & (ttr > 0), np.isfinite(tte) & (tte > 0)
        Xtr, Xte = design(tr, cols)[oktr], design(te, cols)[okte]
        mu, sdv = Xtr.mean(0), Xtr.std(0); sdv[sdv < 1e-8] = 1.0
        Ztr, Zte = (Xtr - mu) / sdv, (Xte - mu) / sdv
        etr, ttr = etr[oktr].astype(int), ttr[oktr]
        df = pd.DataFrame(Ztr, columns=names); df["T"] = ttr; df["E"] = etr
        ph, n_ph = _fb(lambda **kw: CoxPHFitter(penalizer=PEN).fit(df, "T", "E", **kw))
        pht = proportional_hazard_test(ph, df, time_transform="rank")
        fr = {"fold": k, "ph_beta_fistula": float(ph.params_[names[fi]]),
              "ph_test_p_fistula": float(pht.summary.loc[names[fi], "p"]),
              **({} if n_ph == "default" else {"ph_fit": n_ph})}
        b = ph.params_[names].to_numpy()
        z0 = np.zeros(len(ttr))
        oof["ph"].loc[te.index[okte]] = breslow_risk(b, Ztr, z0, ttr, etr, None, None, Zte, None, 0, H)
        for cut, key in ((1.0, "tv1"), (2.0, "tv2")):
            early = pd.DataFrame(Ztr, columns=names); early["start"] = 0.0; early["stop"] = np.minimum(ttr, cut)
            early["E"] = np.where(ttr <= cut, etr, 0); early["late"] = 0.0; early["id"] = np.arange(len(ttr))
            late = pd.DataFrame(Ztr[ttr > cut], columns=names); late["start"] = cut; late["stop"] = ttr[ttr > cut]
            late["E"] = etr[ttr > cut]; late["late"] = Ztr[ttr > cut, fi]; late["id"] = np.arange(len(ttr))[ttr > cut]
            ep = pd.concat([early, late], ignore_index=True)
            tv, n_tv = _fb(lambda **kw: CoxTimeVaryingFitter(penalizer=PEN).fit(ep, id_col="id", event_col="E", start_col="start",
                                                                              stop_col="stop", **kw))
            if n_tv != "default":
                fr[f"{key}_fit"] = n_tv
            bt = tv.params_[names].to_numpy(); gm = float(tv.params_["late"])
            fr[f"{key}_beta_fistula_early"] = float(bt[fi]); fr[f"{key}_beta_fistula_late"] = float(bt[fi] + gm)
            fr[f"{key}_gamma"] = gm; fr[f"{key}_gamma_p"] = float(tv.summary.loc["late", "p"])
            oof[key].loc[te.index[okte]] = breslow_risk(bt, ep[names].to_numpy(), ep.start.to_numpy(), ep.stop.to_numpy(),
                                                        ep.E.to_numpy(), ep.late.to_numpy(), gm, Zte, Zte[:, fi], cut, H)
        folds.append(fr)
        print(f"A21 fold {k}: PH beta_fist {fr['ph_beta_fistula']:.3f} (PH test p {fr['ph_test_p_fistula']:.3g}) | "
              f"1y: early {fr['tv1_beta_fistula_early']:.3f} late {fr['tv1_beta_fistula_late']:.3f}", flush=True)
    res["folds"] = folds
    oofr = {kk: v[ok].to_numpy() for kk, v in oof.items()}
    for kk in oofr:
        res[kk] = {**cblock(e, t, oofr[kk], g), "calibration_5y": calib5(e, t, oofr[kk], H)}
    for kk in ("tv1", "tv2"):
        dlt = oofr[kk] - oofr["ph"]
        res[f"{kk}_vs_ph"] = {"paired_c": paired_delta(e, t, oofr[kk], oofr["ph"], g),
                              "abs_change_5y_risk": {"mean": float(np.mean(np.abs(dlt))), "p90": float(np.percentile(np.abs(dlt), 90)),
                                                     "max": float(np.max(np.abs(dlt)))},
                              "share_change_gt_5pts": float(np.mean(np.abs(dlt) > 0.05))}
    save("A21", res)

# ------------------------------------------------------------------ A22 TabFM horizon counts
if "A22" in TODO:
    HORIZONS, MAXCTX = (1.0, 2.0, 3.0, 5.0, 7.0), 768
    o = "surgery"; res = {"outcome": o, "horizons": list(HORIZONS), "max_context": MAXCTX, "pos_cap": MAXCTX // 4, "folds": []}
    for k, (tr, te) in designs.items():
        etr, ttr = outcome_arrays(tr, o)
        oktr = np.isfinite(ttr) & (ttr > 0); etr, ttr = etr[oktr].astype(int), ttr[oktr]
        fd = {"fold": k, "n_train_rows": int(len(ttr)), "train_events": int(etr.sum())}
        for h in HORIZONS:
            known = ((etr == 1) & (ttr <= h)) | (ttr >= h); yh = ((etr == 1) & (ttr <= h)).astype(int)
            nk, npos = int(known.sum()), int(yh[known].sum())
            if nk <= MAXCTX:
                cpos, cn = npos, nk
            else:   # subsample() of nested_full_tabfm.py
                cpos = min(npos, max(MAXCTX // 4, 1)); cneg = MAXCTX - cpos
                if cneg > nk - npos:
                    cneg = nk - npos; cpos = min(npos, MAXCTX - cneg)
                cn = cpos + cneg
            fd[f"h{h:g}"] = {"usable_rows": nk, "excluded_censored_before_h": int(len(ttr) - nk), "positives": npos,
                             "prevalence_usable": npos / nk if nk else None, "context_rows": cn, "context_positives": cpos,
                             "prevalence_context": cpos / cn if cn else None}
        res["folds"].append(fd)
    print("A22:", json.dumps({f"fold{d['fold']}": {h: (d[h]['usable_rows'], d[h]['positives']) for h in d if h.startswith('h')}
                              for d in res["folds"][:1]}), flush=True)
    save("A22", res)
