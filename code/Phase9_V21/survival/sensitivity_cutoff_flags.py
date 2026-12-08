"""Sensitivity checks 5 (surgery cutoff 2025-09-15) and 7 (prior-event flags filled for has_clinical=0 rows)."""
import sqlite3, numpy as np, pandas as pd, warnings
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
warnings.filterwarnings("ignore")
C = "/path/to/data/Phase9_V21/clean_cd"
LAB = ["ileum_inflammation","ileum_wall_enhancement","ileum_wall_thickness","ileum_dwi","ileum_stenosis","ileum_pre_stenotic_dil","ileum_comb_sign","ileum_fistula","colon_inflammation","ileum_mesenteric_edema"]
CLIN = ["Time_to_index","age_at_diagnosis","CCI_at_diagnosis","disease_activity_5","SES_points","diagnostic_delay","had_surgery_before","had_steroid_dep_before","had_biologic_switch_before","had_EIM_before","had_perianal_before","sex","has_clinical"]
P = [f"pred_{l}" for l in LAB]; CL = [f"clinical_{c}" for c in CLIN]
SETS = {"combined": P + CL, "imaging": P, "clinical": CL}
v1 = pd.read_csv(f"{C}/phase2_survival_cd_from_master.csv", low_memory=False)
z = v1[(v1.has_clinical == 0) & (v1.modality == "mr")]
print("item 6: unique values among the 113 MR has_clinical=0 rows:", {c: z[c].nunique() for c in ["Time_to_index","age_at_diagnosis","SES_points","diagnostic_delay","sex"]},
      "| example values:", z[["Time_to_index","age_at_diagnosis","SES_points","diagnostic_delay","sex"]].head(3).round(3).to_dict("records"))
h1 = v1[v1.has_clinical == 1]
print("        has_clinical=1 medians:", h1[["Time_to_index","age_at_diagnosis","SES_points","diagnostic_delay"]].median().round(3).to_dict())
a2 = pd.read_csv("/path/to/data/Phase9_V21/predictions/a2_cd_all.csv")[["accession_number"] + P].drop_duplicates("accession_number")
o = pd.read_sql('SELECT accession_number, date, "time_to_1.0" t10, "time_to_1.1" t11, "time_to_2.0" t20, "time_to_3.0" t30, Time_to_death FROM outcomes',
                sqlite3.connect("file:/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db?mode=ro", uri=True))
for c in ["t10","t11","t20","t30","Time_to_death"]: o[c] = pd.to_numeric(o[c], errors="coerce")
o["scan"] = pd.to_datetime(o.date, utc=True).dt.tz_localize(None).dt.normalize()
base = pd.read_csv(f"{C}/v2_outcomes/phase2_survival_cd_from_master_v2.csv", low_memory=False).merge(a2, on="accession_number").merge(o, on="accession_number", how="left")
for c in CLIN: base[f"clinical_{c}"] = pd.to_numeric(base[c], errors="coerce")
def oof(X, e, t, fold):
    r = np.full(len(X), np.nan)
    for k in sorted(np.unique(fold)):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-8] = 1.0
        cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200)
        cox.fit((X[tr]-mu)/sd, Surv.from_arrays(e[tr], t[tr]))
        nnz = (np.abs(cox.coef_) > 1e-6).sum(axis=0); cand = np.where((nnz >= 5) & (nnz <= 15))[0]
        a = int(cand[len(cand)//2]) if len(cand) else int(np.argmin(np.abs(nnz-10)))
        r[te] = cox.predict((X[te]-mu)/sd, alpha=cox.alphas_[a])
    return r
def boot(e, t, r, pid, n=300):
    up = np.unique(pid); ix = {p: np.where(pid == p)[0] for p in up}; rng = np.random.default_rng(0)
    return np.percentile([concordance_index_censored(e[s], t[s], r[s])[0] for s in (np.concatenate([ix[p] for p in rng.choice(up, len(up))]) for _ in range(n))], [2.5, 97.5]).round(3).tolist()
def run(tag, d, outcomes):
    for oc in outcomes:
        e = d[f"event_{oc}"].fillna(0).to_numpy().astype(bool); t = d[f"duration_{oc}"].to_numpy(float); res = {}
        for s, f in SETS.items():
            r = oof(d[f].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float), e, t, d.fold.to_numpy())
            res[s] = round(concordance_index_censored(e, t, r)[0], 3)
            if s == "combined": ci = boot(e, t, r, d.patient_id.astype(str).to_numpy())
        print(f"{tag:58s} {oc:9s} events {int(e.sum()):5d} | combined {res['combined']} {ci} | imaging {res['imaging']} | clinical {res['clinical']}", flush=True)
run("A. v2 baseline", base, ["surgery", "steroid", "biologic"])
# 5. surgery follow-up to the surgery-data end (2025-09-15) instead of the common 2024-06-30 cutoff
b = base.copy()
fu = (pd.Timestamp("2025-09-15") - b.scan).dt.days / 365.25
death = b.Time_to_death.where(b.Time_to_death > 0)
end = np.minimum(fu, 10.0); end = np.where(death.notna() & (death < end), death, end)
ev = (b.t11 > 0) & (b.t11 <= end)
b["event_surgery"] = ev.astype(int); b["duration_surgery"] = np.where(ev, b.t11, end)
run("B. surgery cutoff 2025-09-15 (item 5)", b, ["surgery"])
# 7. prior-event flags taken from time_to_X.0 < 0 for EVERY row (incl. has_clinical = 0)
c = base.copy()
for flag, col in (("had_surgery_before", "t10"), ("had_steroid_dep_before", "t20"), ("had_biologic_switch_before", "t30")):
    newv = (c[col] < 0).astype(float)
    print(f"item 7: {flag}: flagged before {int((c[f'clinical_{flag}'] == 1).sum())} -> after {int(newv.sum())}")
    c[f"clinical_{flag}"] = newv
run("C. prior flags filled for all rows (item 7)", c, ["surgery", "steroid", "biologic"])
