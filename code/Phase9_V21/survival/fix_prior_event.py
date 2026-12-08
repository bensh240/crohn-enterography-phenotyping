#!/usr/bin/env python
"""Stage-2 before/after: prior-event outcome fix.

BEFORE = the published / production table (event from time_to_X.0, so rows with a prior event are
always event 0 at 10 y). AFTER = same table, but for every row linked to `outcomes` the event comes
from time_to_X.1 (first event AFTER the scan). Prior-event flags (from .0) are unchanged.
Same protocol as export_production_cox.py / paper_numbers.py: shipped `fold` column, per-fold
standardisation, Coxnet l1_ratio 0.5, alpha = midpoint of the path keeping 5-15 non-zero coefs.
Read-only on the DB; writes only to OUT (new folder).
"""
import os, json, sqlite3
import numpy as np, pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from lifelines import KaplanMeierFitter

ROOT = "/path/to/data/Phase9_V21"
CLEAN, PRED = f"{ROOT}/clean_cd", f"{ROOT}/predictions"
DB = "/path/to/registry_db/epiirn_150626.db"
OUT = f"{CLEAN}/fix_prior_event"
LABELS = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi",
          "ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_comb_sign", "ileum_fistula",
          "colon_inflammation", "ileum_mesenteric_edema"]
CLINICAL = ["Time_to_index", "age_at_diagnosis", "CCI_at_diagnosis", "disease_activity_5", "SES_points",
            "diagnostic_delay", "had_surgery_before", "had_steroid_dep_before", "had_biologic_switch_before",
            "had_EIM_before", "had_perianal_before", "sex", "has_clinical"]
PRED_COLS = [f"pred_{l}" for l in LABELS]; CLIN_COLS = [f"clinical_{c}" for c in CLINICAL]
FEATS = PRED_COLS + CLIN_COLS
SETS = {"combined": FEATS, "imaging": PRED_COLS, "clinical": CLIN_COLS}
OUTCOMES = {"surgery": ("1", "had_surgery_before"), "steroid": ("2", "had_steroid_dep_before"),
            "biologic": ("3", "had_biologic_switch_before")}
MAX_FU = 10.0
np.random.seed(42)


def fit(Xtr, ytr):
    cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200)
    cox.fit(Xtr, ytr)
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    cand = np.where((nnz >= 5) & (nnz <= 15))[0]
    a_ix = int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - 10)))
    return cox, a_ix


def cidx(e, t, r):
    return float(concordance_index_censored(e, t, r)[0])


def boot_ci(e, t, r, pid, n=300):
    up = np.unique(pid); idx = {p: np.where(pid == p)[0] for p in up}; rng = np.random.default_rng(0); vals = []
    for _ in range(n):
        s = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if e[s].sum() > 0: vals.append(cidx(e[s], t[s], r[s]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def oof(X, e, t, fold):
    r = np.full(len(X), np.nan)
    for k in sorted(np.unique(fold)):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-8] = 1.0
        cox, a = fit((X[tr] - mu) / sd, Surv.from_arrays(e[tr], t[tr]))
        r[te] = cox.predict((X[te] - mu) / sd, alpha=cox.alphas_[a])
    return r


surv = pd.read_csv(f"{CLEAN}/phase2_survival_cd_from_master.csv", low_memory=False)
a2 = pd.read_csv(f"{PRED}/a2_cd_all.csv")
d = surv.merge(a2[["accession_number"] + PRED_COLS].drop_duplicates("accession_number"),
               on="accession_number", how="inner").reset_index(drop=True)
for c in CLINICAL:
    d[f"clinical_{c}"] = pd.to_numeric(d[c], errors="coerce")
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
cols = ", ".join(f'"time_to_{k}.{j}" t{k}{j}' for k in "123" for j in "01")
o = pd.read_sql(f"SELECT accession_number, {cols} FROM outcomes", con)
for c in o.columns[1:]: o[c] = pd.to_numeric(o[c], errors="coerce")
d = d.merge(o, on="accession_number", how="left")
linked = d.accession_number.isin(o.accession_number).to_numpy()
print(f"rows {len(d)}  patients {d.patient_id.nunique()}  linked to outcomes {linked.sum()}")

# corrected labels
for oc, (k, flag) in OUTCOMES.items():
    e0 = pd.to_numeric(d[f"event_{oc}"], errors="coerce").fillna(0).astype(int)
    t0 = pd.to_numeric(d[f"duration_{oc}"], errors="coerce")
    mism = int(((d[f"t{k}0"] > 0).astype(int) != e0)[linked].sum())
    t1 = d[f"t{k}1"]
    e1 = e0.copy(); dur1 = t0.copy()
    e1[linked] = (t1[linked] > 0).astype(int)
    dur1[linked] = np.where(t1[linked] > 0, t1[linked], MAX_FU)
    d[f"event_{oc}_fix"], d[f"duration_{oc}_fix"] = e1, dur1
    print(f"{oc}: events before {int(e0.sum())} after {int(e1.sum())} (+{int(e1.sum() - e0.sum())}); "
          f"rows whose event changed {int((e1 != e0).sum())}; table-vs-.0 mismatch on linked rows {mism}")

X_all = {s: d[f].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float) for s, f in SETS.items()}
pid_all = d.patient_id.astype(str).to_numpy(); mod_all = d.modality.to_numpy()
res = {}
for oc, (k, flag) in OUTCOMES.items():
    res[oc] = {}
    for ver, (ec, tc) in {"before": (f"event_{oc}", f"duration_{oc}"), "after": (f"event_{oc}_fix", f"duration_{oc}_fix")}.items():
        e = pd.to_numeric(d[ec], errors="coerce").fillna(0).to_numpy().astype(bool)
        t = pd.to_numeric(d[tc], errors="coerce").to_numpy(float)
        ok = np.isfinite(t) & (t > 0)
        e, t, fold, pid, mod = e[ok], t[ok], d.loc[ok, "fold"].to_numpy(), pid_all[ok], mod_all[ok]
        r = {"n": int(ok.sum()), "events": int(e.sum())}
        for s in SETS:
            rk = oof(X_all[s][ok], e, t, fold)
            r[f"c_{s}"] = cidx(e, t, rk)
            if s == "combined":
                r["c_combined_ci"] = boot_ci(e, t, rk, pid)
                for m in ("mr", "ct"):
                    mm = mod == m
                    if e[mm].sum() > 0: r[f"c_combined_{m}"] = cidx(e[mm], t[mm], rk[mm])
        # full fit on combined: standardized HRs
        X = X_all["combined"][ok]; mu, sd = X.mean(0), X.std(0); sd[sd < 1e-8] = 1.0
        cox, a = fit((X - mu) / sd, Surv.from_arrays(e, t)); coef = cox.coef_[:, a]
        r["hr_std"] = {f.replace("pred_", "").replace("clinical_", ""): round(float(np.exp(b)), 3)
                       for f, b in zip(FEATS, coef) if abs(b) > 1e-6}
        prior = d.loc[ok, f"clinical_{flag}"].to_numpy() == 1
        r["event_rate_prior1"] = float(e[prior].mean()) if prior.any() else None
        r["event_rate_prior0"] = float(e[~prior].mean())
        km = KaplanMeierFitter().fit(t, e); r["km_5y"] = float(1 - km.survival_function_at_times(5).iloc[0])
        res[oc][ver] = r

os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/before_after_2026-10-05.json", "w"), indent=1)
keep = ["accession_number", "patient_id", "modality", "fold"] + [f"{p}_{oc}_fix" for oc in OUTCOMES for p in ("event", "duration")]
d[keep].to_csv(f"{OUT}/corrected_events.csv", index=False)

print("\n=== BEFORE vs AFTER (pooled OOF C-index, shipped folds)")
for oc in OUTCOMES:
    b, a = res[oc]["before"], res[oc]["after"]
    print(f"\n[{oc}] events {b['events']} -> {a['events']} | KM 5y {b['km_5y']:.3f} -> {a['km_5y']:.3f}")
    for s in SETS:
        print(f"   C {s:9s} {b['c_' + s]:.4f} -> {a['c_' + s]:.4f}  ({a['c_' + s] - b['c_' + s]:+.4f})")
    print(f"   C combined 95% CI  {np.round(b['c_combined_ci'], 3).tolist()} -> {np.round(a['c_combined_ci'], 3).tolist()}")
    print(f"   C combined MR {b.get('c_combined_mr', float('nan')):.4f} -> {a.get('c_combined_mr', float('nan')):.4f} | CT {b.get('c_combined_ct', float('nan')):.4f} -> {a.get('c_combined_ct', float('nan')):.4f}")
    print(f"   imaging gain over clinical {b['c_combined'] - b['c_clinical']:+.4f} -> {a['c_combined'] - a['c_clinical']:+.4f}")
    print(f"   event rate prior=1 {b['event_rate_prior1']:.3f} -> {a['event_rate_prior1']:.3f} | prior=0 {b['event_rate_prior0']:.3f} -> {a['event_rate_prior0']:.3f}")
    flag = OUTCOMES[oc][1]
    print(f"   std HR {flag}: {b['hr_std'].get(flag, 'dropped')} -> {a['hr_std'].get(flag, 'dropped')}")
    print(f"   HRs after: {a['hr_std']}")
print("\nwritten:", OUT)
