"""ENRICHED-PRIMARY variant (11 Nov 2026) of scripts/label_set_sensitivity.py: the clinical block is the 13 registry
variables + the 96 laboratory / medication columns (S2_PRIMARY=enriched, cohort labfix or <cohort>_labfix), and the
"paper" alpha rule is the one of the main analysis for wide feature sets (5-40 non-zero when > 30 features,
stage2_common.fit_predict). Output: <cohort dir>/enriched_primary/label_set_sensitivity.json (refuses to overwrite).
  S2_PRIMARY=enriched CROHN_COHORT=labfix CROHN_OUTCOMES_VERSION=v3 python revision_extra/label_set_sensitivity_enr.py
Original text:
Do the 10 frequent HSMP-BERT labels we did NOT model add prognostic information?
Read-only. Same Stage-2 protocol as paper_numbers.py (fold column, elastic-net l1_ratio 0.5,
per-fold standardisation, outcome-blind alpha rule, patient-clustered bootstrap).
All imaging features here are REPORT-DERIVED labels (all_preds), for both label sets.

Run on argus01 (crohn_vlm env, CPU, ~30 min): python label_set_sensitivity.py
Output: clean_cd/label_set_sensitivity.json (copy in Phase9_V21/results/).

Results 2026-10-05, delta C-index R20+clin minus R10+clin [patient-clustered paired bootstrap 95% CI]:
  paper rule (<=15 non-zero): surgery -0.006 [-0.009,-0.003]  steroid +0.006 [-0.012,+0.027]  biologic -0.001 [-0.003,+0.001]
  uncapped rule:              surgery +0.000 [-0.002,+0.002]  steroid +0.011 [-0.003,+0.027]  biologic +0.002 [-0.002,+0.005]
  Sanity: P10+clin (paper model) reproduces locked 0.791 / 0.655 / 0.643 under the paper rule.
  Reading: the 10 frequent labels we did not model add nothing for surgery; small non-significant
  colonic-driven gain for steroid dependence. The surgery drop under the paper rule is the 15-cap."""
import json, sqlite3, warnings
import numpy as np, pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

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
rng = np.random.default_rng(42)

SURV = SURV_TABLE
A2 = "/path/to/data/Phase9_V21/predictions/a2_cd_all.csv"
DB = "file:/path/to/registry_db/OldDatabases/epirn_reports_v3a.db?mode=ro"

SEL = ["Ileum_inflammation", "Ileum_wall_enhancement", "Ileum_wall_thickness", "Ileum_dwi", "Ileum_stenosis",
       "Ileum_pre_stenotic_dil", "Ileum_comb_sign", "Ileum_fistula", "Colon_inflammation",
       "Ileum_mesenteric_edema_OR_fat_stranding"]
# the other 10 labels with >=100 positives in the V12 development training split (n=4,977)
EXTRA = ["Sigmoid_inflammation", "Colon_wall_thickness", "Sigmoid_wall_thickness", "Cecum_wall_thickness",
         "Colon_wall_enhancement", "Cecum_inflammation", "Sigmoid_wall_enhancement", "Cecum_wall_enhancement",
         "Jej_inflammation", "Jej_wall_thickness"]
COLONIC = EXTRA[:8]
CLINICAL = ["Time_to_index", "age_at_diagnosis", "CCI_at_diagnosis", "disease_activity_5", "SES_points",
            "diagnostic_delay", "had_surgery_before", "had_steroid_dep_before", "had_biologic_switch_before",
            "had_EIM_before", "had_perianal_before", "sex", "has_clinical"]
PRED = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi", "ileum_stenosis",
        "ileum_pre_stenotic_dil", "ileum_comb_sign", "ileum_fistula", "colon_inflammation", "ileum_mesenteric_edema"]
OUTCOMES = ["surgery", "steroid", "biologic"]
NBOOT = 1000

surv = pd.read_csv(SURV, low_memory=False)
con = sqlite3.connect(DB, uri=True)
cols = [c + "_0_1" for c in SEL + EXTRA]
ap = pd.read_sql(f"select accession_number, {', '.join(cols)} from all_preds", con)
for c in cols:
    ap[c] = (pd.to_numeric(ap[c], errors="coerce").fillna(0) >= 1).astype(float)
ap = ap.groupby("accession_number", as_index=False)[cols].max()          # 106 duplicated accessions -> any positive
ap.columns = ["accession_number"] + [f"rep_{c[:-4]}" for c in cols]
a2 = pd.read_csv(A2)[["accession_number"] + [f"pred_{p}" for p in PRED]].drop_duplicates("accession_number")
d = surv.merge(ap, on="accession_number", how="left").merge(a2, on="accession_number", how="left")
assert len(d) == len(surv) and d[f"rep_{SEL[0]}"].notna().all() and d["pred_ileum_fistula"].notna().all()
for c in CLINICAL:
    d[f"clin_{c}"] = pd.to_numeric(d[c], errors="coerce")
CLIN = [f"clin_{c}" for c in CLINICAL]
import re as _re
assert _os.environ.get("S2_PRIMARY") == "enriched" and COHORT.endswith("labfix"), "enriched-primary variant"
ENR = ([c for c in surv.columns if _re.match(r"lab_.*_recent_4q_", c)] +
       [c for c in surv.columns if _re.match(r"med_.*_(ever_before|active|n_courses_before|total_days_before)$", c)])
assert len(ENR) == 96, len(ENR)
CLIN = CLIN + ENR
OUT_JSON = f"{OUT_DIR}/enriched_primary/label_set_sensitivity.json"
_os.makedirs(_os.path.dirname(OUT_JSON), exist_ok=True)
if _os.path.exists(OUT_JSON):
    raise SystemExit(f"REFUSE: {OUT_JSON} exists")
R10 = [f"rep_{c}" for c in SEL]
R20 = R10 + [f"rep_{c}" for c in EXTRA]
RCOL = R10 + [f"rep_{c}" for c in COLONIC]
P10 = [f"pred_{p}" for p in PRED]

prev = {c: {"mr": float(d.loc[d.modality == "mr", f"rep_{c}"].mean()), "ct": float(d.loc[d.modality == "ct", f"rep_{c}"].mean()),
            "n_pos": int(d[f"rep_{c}"].sum())} for c in SEL + EXTRA}


def cidx(e, t, r):
    return float(concordance_index_censored(e.astype(bool), t, r)[0])


def fit_alpha(Xtr, ytr, rule):
    cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200)
    cox.fit(Xtr, ytr)
    nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0)
    wide = Xtr.shape[1] > 30                              # main-analysis rule: 5-15 non-zero, 5-40 when > 30 features
    hi = (40 if wide else 15) if rule == "paper" else Xtr.shape[1]   # "free" lets every feature in
    cand = np.where((nnz >= 5) & (nnz <= hi))[0]
    a_ix = int(cand[len(cand) // 2]) if len(cand) else int(np.argmin(np.abs(nnz - (25 if wide else 10))))
    return cox, cox.alphas_[a_ix], int(nnz[a_ix])


def run(feats, o, rule):
    X = d[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    e = pd.to_numeric(d[f"event_{o}"], errors="coerce").fillna(0).to_numpy().astype(bool)
    t = pd.to_numeric(d[f"duration_{o}"], errors="coerce").to_numpy(float)
    ok = np.isfinite(t) & (t > 0)
    fold = d["fold"].to_numpy()
    oof = np.full(len(X), np.nan); nnzs = []
    for k in sorted(np.unique(fold[ok])):
        tr = np.where(ok & (fold != k))[0]; te = np.where(ok & (fold == k))[0]
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-8] = 1.0
        cox, a, nz = fit_alpha((X[tr] - mu) / sd, Surv.from_arrays(e[tr], t[tr]), rule)
        oof[te] = cox.predict((X[te] - mu) / sd, alpha=a); nnzs.append(nz)
    return oof, e, t, ok, float(np.mean(nnzs))


def paired_boot(e, t, ra, rb, pid):
    uniq = np.unique(pid); idx = {g: np.where(pid == g)[0] for g in uniq}
    deltas = []
    for _ in range(NBOOT):
        ix = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        deltas.append(cidx(e[ix], t[ix], rb[ix]) - cidx(e[ix], t[ix], ra[ix]))
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


SETS = {"P10+clin (paper model, image probs)": P10 + CLIN,
        "R10+clin": R10 + CLIN, "R20+clin": R20 + CLIN, "R10+colonic8+clin": RCOL + CLIN,
        "R10 only": R10, "R20 only": R20}
COMPARE = [("R10+clin", "R20+clin"), ("R10+clin", "R10+colonic8+clin"), ("R10 only", "R20 only")]
out = {"n": int(len(d)), "cohort": COHORT, "n_clinical_columns": len(CLIN), "prevalence_in_survival_cohort": prev, "results": {}}
for rule in ["paper", "free"]:
    for o in OUTCOMES:
        res = {}; packs = {}
        for name, f in SETS.items():
            oof, e, t, ok, nz = run(f, o, rule)
            packs[name] = (oof, e, t, ok)
            res[name] = {"cindex": cidx(e[ok], t[ok], oof[ok]), "mean_nonzero": nz, "events": int(e[ok].sum()),
                         "mr": cidx(e[ok & (d.modality == "mr").to_numpy()], t[ok & (d.modality == "mr").to_numpy()], oof[ok & (d.modality == "mr").to_numpy()]),
                         "ct": cidx(e[ok & (d.modality == "ct").to_numpy()], t[ok & (d.modality == "ct").to_numpy()], oof[ok & (d.modality == "ct").to_numpy()])}
        pid = d.patient_id.astype(str).to_numpy()
        for a, b in COMPARE:
            oa, e, t, ok = packs[a]; ob = packs[b][0]
            res[f"delta {b} - {a}"] = {"delta": cidx(e[ok], t[ok], ob[ok]) - cidx(e[ok], t[ok], oa[ok]),
                                       "ci95": paired_boot(e[ok], t[ok], oa[ok], ob[ok], pid[ok])}
        out["results"][f"{rule}/{o}"] = res
        print(f"[{rule}] {o}: " + " | ".join(f"{k} {v['cindex']:.4f}" for k, v in res.items() if "cindex" in v), flush=True)
        for k, v in res.items():
            if k.startswith("delta"):
                print(f"      {k}: {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]", flush=True)
json.dump(out, open(OUT_JSON, "x"), indent=1)
print("done")
