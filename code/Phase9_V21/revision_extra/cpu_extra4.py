"""cpu_extra4.py - four analyses the revised manuscript still quoted from the SUBMITTED features (26 Oct 2026),
now on the FULLY nested features (nested_full_stage2.py design; Cox refit per outer fold on the inner cross-fitted
features, scored on the outer model's features; same Coxnet recipe and alpha rule). Primary features = combined9.

  A42  calibration by horizon, as paper_numbers.py: integrated Brier score over 25 points between the 10th and 90th
       percentile of event times (IPCW from the whole cohort), patient-cluster bootstrap CI (1,000), Brier score and
       time-dependent AUC at 1 / 3 / 5 y, Kaplan-Meier observed vs mean predicted risk at 1 / 3 / 5 y
  A43  log-rank test across tertiles of the OOF risk (the tertiles of A8 / Fig. 5b), 3 outcomes
  A44  one examination per patient: the chronologically first examination (scan date from the registry outcomes table;
       undated -> longest surgery follow-up), refit in the nested design restricted to those rows
  A45  surgery follow-up extended to the end of the surgery data (2025-09-15), as survival/v3_reruns_cutoff_ibs.py;
       death and 10 years still censor; refit in the nested design

Gates (the script stops if any fails): the refit reproduces nested_full_img_stage2.json combined9 C for each outcome
and the stored OOF risks (max |diff| < 1e-9); A43 tertile 5-y incidence reproduces A8.

  CROHN_OUTCOMES_VERSION=v3 python revision_extra/cpu_extra4.py [--only A42,A43,A44,A45]     (argus01, CPU)
Writes clean_cd/v3_outcomes/revx_<A>.json (refuses to overwrite); RX_TEST_DIR=<dir> writes there instead.
"""
import argparse
import json
import os
import sqlite3
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import brier_score, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nested_full"))
from stage2_common import (SYN, OUT_DIR, COHORT, OUTCOMES_VERSION, P9, C, OUTCOMES, PRED_ROOT, oof_csv, load_surv,  # noqa: E402
                           design, outcome_arrays, cidx, boot_ci, nested_designs)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
assert OUTCOMES_VERSION == "v3" and COHORT in ("all", "labfix")
ap = argparse.ArgumentParser()
ap.add_argument("--only", default="A42,A43,A44,A45")
ap.add_argument("--nboot", type=int, default=1000)
args = ap.parse_args()
TODO = args.only.split(",")
TEST_DIR = os.environ.get("RX_TEST_DIR")
OUTD = TEST_DIR or OUT_DIR
HORIZONS = (1.0, 3.0, 5.0)
DB_OUT = "file:/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db?mode=ro"


def out_path(a):
    return f"{OUTD}/revx_{a}.json"


for a in TODO:
    if os.path.exists(out_path(a)) and os.environ.get("NFULL_OVERWRITE") != "1":
        sys.exit(f"REFUSE: {out_path(a)} exists")


def save(a, obj):
    obj = {"config": {"outcomes_version": OUTCOMES_VERSION, "design": "fully nested (nested_full_stage2.py)",
                      "features": "combined9 = 9 shared findings + 13 clinical unless stated"}, **obj}
    json.dump(obj, open(out_path(a), "w"), indent=1, default=float)
    print(f"WROTE {a} -> {out_path(a)}")


def alpha_rule(cox, p):
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    lo, hi = (5, 40) if p > 30 else (5, 15)
    cand = np.where((nnz >= lo) & (nnz <= hi))[0]
    return int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - (25 if p > 30 else 10))))


def nested_refit(raw, designs, cols, o, rows=None, grid=None):
    """OOF risk over raw rows inside the nested design (same recipe as cpu_analyses.nested_refit);
    grid: also return OOF survival probabilities on the grid (Breslow baseline of each fold's Coxnet)."""
    r = pd.Series(np.nan, index=raw.index)
    S = None if grid is None else np.full((len(raw), len(grid)), np.nan)
    Hs = None if grid is None else np.full((len(raw), len(HORIZONS)), np.nan)
    pos = {ix: i for i, ix in enumerate(raw.index)}
    for k, (tr, te) in designs.items():
        if rows is not None:
            tr, te = tr[rows[tr.index].to_numpy()], te[rows[te.index].to_numpy()]
        etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
        oktr = np.isfinite(ttr) & (ttr > 0); okte = np.isfinite(tte) & (tte > 0)
        Xtr, Xte = design(tr, cols)[oktr], design(te, cols)[okte]
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1.0
        cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200,
                                     fit_baseline_model=grid is not None)
        cox.fit((Xtr - mu) / sd, Surv.from_arrays(etr[oktr], ttr[oktr]))
        ai = alpha_rule(cox, Xtr.shape[1])
        Z = (Xte - mu) / sd
        r.loc[te.index[okte]] = cox.predict(Z, alpha=cox.alphas_[ai])
        if grid is not None:
            fns = cox.predict_survival_function(Z, alpha=cox.alphas_[ai])
            for ix, fn in zip(te.index[okte], fns):
                S[pos[ix]] = [fn(min(max(u, fn.x[0]), fn.x[-1])) for u in grid]
                Hs[pos[ix]] = [fn(min(h, fn.x[-1])) for h in HORIZONS]      # exact horizon, as cpu_analyses A9
    return r, (S if grid is None else (S, Hs))


def cblock(e, t, r, g):
    return {"n": int(len(e)), "events": int(e.sum()), "c": cidx(e, t, r), "ci": boot_ci(e, t, r, g)}


raw = load_surv().reset_index(drop=True)
designs = nested_designs(raw)
oof = pd.read_csv(oof_csv())
assert (oof.accession_number.astype(str).to_numpy() == raw.accession_number.to_numpy()).all()
REF = json.load(open(f"{OUT_DIR}/nested_full_img_stage2.json"))
pid_all = raw.patient_id.astype(str).to_numpy()
COLS = {"combined9": P9 + C, "imaging9": P9, "clinical": C}

# ------------------------------------------------------------------ gate: the refit reproduces the stored results
base = {}
for o in OUTCOMES:
    e, t = outcome_arrays(raw, o)
    ok = np.isfinite(t) & (t > 0)
    r, _ = nested_refit(raw, designs, COLS["combined9"], o)
    stored = oof[f"risk_{o}_combined9"].to_numpy()
    d = np.nanmax(np.abs(r.to_numpy()[ok] - stored[ok]))
    c = cidx(e[ok], t[ok], r.to_numpy()[ok])
    assert d < 1e-9 and abs(c - REF[o]["combined9"]["pooled"]) < 1e-9, (o, d, c, REF[o]["combined9"]["pooled"])
    base[o] = (ok, e, t)
    print(f"gate {o}: C {c:.6f} = stored, max |risk diff| {d:.1e}")

# ------------------------------------------------------------------ A42 calibration by horizon, IBS, tdAUC
if "A42" in TODO:
    res = {}
    for o in OUTCOMES:
        ok, e, t = base[o]
        e, t, g = e[ok], t[ok], pid_all[ok]
        lo, hi = np.percentile(t[e], [10, 90]); grid = np.linspace(lo, hi, 25)
        r, (S, Hs) = nested_refit(raw, designs, COLS["combined9"], o, grid=grid)
        r, S, Hs = r.to_numpy()[ok], S[ok], Hs[ok]
        assert np.isfinite(S).all() and abs(cidx(e, t, r) - REF[o]["combined9"]["pooled"]) < 1e-9
        y = Surv.from_arrays(e, t)
        times = grid[(grid > t.min()) & (grid < t.max())]
        keep = [i for i, u in enumerate(grid) if u in times]
        ibs = float(integrated_brier_score(y, y, S[:, keep], times))
        rng = np.random.default_rng(42); up = np.unique(g); ix = {p: np.where(g == p)[0] for p in up}; vals = []
        for b in range(args.nboot):
            s = np.concatenate([ix[p] for p in rng.choice(up, len(up))])
            tb, eb = t[s], e[s]
            m = (times > tb.min()) & (times < tb.max())
            yb = Surv.from_arrays(eb, tb)
            vals.append(float(integrated_brier_score(yb, yb, S[s][:, np.array(keep)[m]], times[m])))
        per_h = {}
        km = KaplanMeierFitter().fit(t, e)
        for hi_, h in enumerate(HORIZONS):
            sh = np.clip(Hs[:, hi_], 1e-6, 1 - 1e-6)
            per_h[str(h)] = {"brier": float(brier_score(y, y, sh.reshape(-1, 1), [h])[1][0]),
                             "td_auc": float(cumulative_dynamic_auc(y, y, r, [h])[0][0]),
                             "observed_incidence_km": float(1 - km.predict(h)),
                             "mean_predicted_risk": float(np.mean(1 - sh)), "n_at_risk": int((t >= h).sum())}
        if o == "surgery":                      # the 5-y mean prediction must reproduce A9 (same exact-horizon rule)
            a9 = json.load(open(f"{OUT_DIR}/nested_full_img_cpu_A9.json"))["surgery"]["all"]["mean_pred_5y"]
            assert abs(float(np.mean(1 - Hs[:, HORIZONS.index(5.0)])) - a9) < 1e-9, (np.mean(1 - Hs[:, 2]), a9)
        res[o] = {"n": int(len(e)), "events": int(e.sum()), "ibs": ibs,
                  "horizon_rule": "survival evaluated exactly at 1/3/5 y (not interpolated on the IBS grid)",
                  "ibs_ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                  "n_boot": args.nboot, "ibs_grid_years": [float(lo), float(hi)], "horizons": per_h}
        print(f"A42 {o}: IBS {ibs:.4f} {res[o]['ibs_ci95']}  " +
              "  ".join(f"{h}: obs {v['observed_incidence_km']:.3f} pred {v['mean_predicted_risk']:.3f} "
                        f"tdAUC {v['td_auc']:.3f}" for h, v in per_h.items()))
    save("A42", res)

# ------------------------------------------------------------------ A43 log-rank across OOF risk tertiles
if "A43" in TODO:
    a8 = json.load(open(f"{OUT_DIR}/nested_full_img_cpu_A8.json"))
    res = {}
    for o in OUTCOMES:
        ok, e, t = base[o]
        r = oof[f"risk_{o}_combined9"].to_numpy()[ok]; e, t = e[ok], t[ok]
        grp = pd.qcut(r, 3, labels=["low", "mid", "high"]).astype(str)
        lr = multivariate_logrank_test(t, grp, e)
        inc = {gname: float(1 - KaplanMeierFitter().fit(t[grp == gname], e[grp == gname]).predict(5.0))
               for gname in ("low", "mid", "high")}
        if o in a8 and "low" in a8[o]:
            for gname in inc:
                assert abs(inc[gname] - a8[o][gname]["5y"]["one_minus_km"]) < 1e-9, (o, gname)
        res[o] = {"n": int(len(e)), "events": int(e.sum()), "test_statistic": float(lr.test_statistic),
                  "df": 2, "p": float(lr.p_value), "km_5y_incidence": inc,
                  "n_per_tertile": {gname: int((grp == gname).sum()) for gname in ("low", "mid", "high")}}
        print(f"A43 {o}: chi2 {lr.test_statistic:.1f} p {lr.p_value:.2e} 5y {inc}")
    save("A43", res)

# ------------------------------------------------------------------ A44 one examination per patient
if "A44" in TODO:
    od = pd.read_sql("SELECT accession_number, date FROM outcomes", sqlite3.connect(DB_OUT, uri=True))
    od["accession_number"] = od.accession_number.astype(str)
    od["scan"] = pd.to_datetime(od.date, utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    b = raw[["accession_number", "patient_id", "duration_surgery"]].merge(
        od.drop_duplicates("accession_number")[["accession_number", "scan"]], on="accession_number", how="left")
    assert len(b) == len(raw)
    b["dur"] = pd.to_numeric(b.duration_surgery, errors="coerce").fillna(-1)
    b["key_date"] = b.scan.fillna(pd.Timestamp("2100-01-01"))         # undated go last within a patient...
    b = b.reset_index().sort_values(["patient_id", "key_date", "dur", "accession_number"],
                                    ascending=[True, True, False, True])
    first_ix = b.groupby("patient_id")["index"].first()
    rows = pd.Series(False, index=raw.index); rows.loc[first_ix.to_numpy()] = True
    n_undated_patients = int(b.groupby("patient_id").scan.apply(lambda s: s.isna().all()).sum())
    res = {"rule": "chronologically first examination per patient by registry scan date; patients whose "
                   "examinations are all undated: longest surgery follow-up; tie-break accession",
           "n": int(rows.sum()), "patients": int(raw.patient_id.nunique()),
           "patients_all_undated": n_undated_patients,
           "n_mr": int((raw.modality[rows] == "mr").sum()), "n_ct": int((raw.modality[rows] == "ct").sum())}
    assert res["n"] == res["patients"]
    for o in OUTCOMES:
        ok, e, t = base[o]
        sel = ok & rows.to_numpy()
        res[o] = {}
        for fs, cols in COLS.items():
            r, _ = nested_refit(raw, designs, cols, o, rows=rows)
            res[o][fs] = cblock(e[sel], t[sel], r.to_numpy()[sel], pid_all[sel])
        print(f"A44 {o}: " + "  ".join(f"{fs} {v['c']:.4f} {np.round(v['ci'], 3).tolist()} ({v['events']} ev)"
                                         for fs, v in res[o].items()))
    save("A44", res)

# ------------------------------------------------------------------ A45 surgery follow-up to 2025-09-15
if "A45" in TODO:
    od = pd.read_sql('SELECT accession_number, date, "time_to_1.1" t11, Time_to_death FROM outcomes',
                     sqlite3.connect(DB_OUT, uri=True))
    for c in ("t11", "Time_to_death"):
        od[c] = pd.to_numeric(od[c], errors="coerce")
    od["accession_number"] = od.accession_number.astype(str)
    od["scan"] = pd.to_datetime(od.date, utc=True).dt.tz_localize(None).dt.normalize()
    b = raw.merge(od.drop_duplicates("accession_number")[["accession_number", "scan", "t11", "Time_to_death"]],
                  on="accession_number", how="left")
    assert len(b) == len(raw) and b.scan.notna().all()
    fu = (pd.Timestamp("2025-09-15") - b.scan).dt.days / 365.25
    death = b.Time_to_death.where(b.Time_to_death > 0)
    end = np.minimum(fu, 10.0); end = np.where(death.notna() & (death < end), death, end)
    ev = (b.t11 > 0) & (b.t11 <= end)
    raw2 = raw.copy()
    raw2["event_surgery"] = ev.astype(int).to_numpy(); raw2["duration_surgery"] = np.where(ev, b.t11, end)
    designs2 = nested_designs(raw2)
    e2, t2 = outcome_arrays(raw2, "surgery"); ok2 = np.isfinite(t2) & (t2 > 0)
    res = {"cutoff": "2025-09-15 (end of surgery data); events from time_to_1.1; death and 10 years censor"}
    for tag, rw, dz, (ok, e, t) in (("baseline_v3", raw, designs, base["surgery"]), ("cutoff_2025_09_15", raw2, designs2, (ok2, e2, t2))):
        res[tag] = {}
        for fs, cols in COLS.items():
            r, _ = nested_refit(rw, dz, cols, "surgery")
            res[tag][fs] = cblock(e[ok], t[ok], r.to_numpy()[ok], pid_all[ok])
        print(f"A45 {tag}: " + "  ".join(f"{fs} {v['c']:.4f} ({v['events']} ev)" for fs, v in res[tag].items()))
    assert abs(res["baseline_v3"]["combined9"]["c"] - REF["surgery"]["combined9"]["pooled"]) < 1e-9
    save("A45", res)
print("DONE")
