#!/usr/bin/env python
"""Two analyses that were not re-run on the corrected (v3) outcome labels (2026-10-08).

1. Surgery-data cutoff sensitivity (as Phase9_V21/survival/sensitivity_cutoff_flags.py item 5, which ran on v2):
   v3 baseline versus surgery follow-up extended to the end of the surgery data (2025-09-15) instead of the common
   30 June 2024 cutoff; events from time_to_1.1, death and 10 years still censor. Same folds and alpha rule.
2. Bootstrap 95% CI of the surgery integrated Brier score (IBS): the out-of-fold survival curves are rebuilt with
   paper_numbers.py's own run_cv (definitions exec'd from that file, CROHN_OUTCOMES_VERSION=v3); the point IBS must
   reproduce paper_numbers.json (0.0886); the CI is a patient-cluster bootstrap (1,000 resamples) of the same IBS.
Run on argus01 (CPU):  CROHN_OUTCOMES_VERSION=v3 python v3_reruns_cutoff_ibs.py
Output: clean_cd/v3_outcomes/v3_reruns_cutoff_ibs.json
"""
import os, sys, json, sqlite3, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("CROHN_OUTCOMES_VERSION", "v3")
assert os.environ["CROHN_OUTCOMES_VERSION"] == "v3"
ROOT = "/path/to/data/Phase9_V21"
PN_SCRIPT = "/path/to/code/Phase9_V21/scripts/paper_numbers.py"
OUT = f"{ROOT}/clean_cd/v3_outcomes/v3_reruns_cutoff_ibs.json"

# ---------------------------------------------------------------- paper_numbers.py definitions + v3 table
src = open(PN_SCRIPT).read()
src = src[:src.index('FEATS = {"combined"')]                     # data loading and helpers only, no result writing
sys.argv = ["paper_numbers.py"]
G = {"__name__": "pn_defs", "__file__": PN_SCRIPT}
exec(compile(src, PN_SCRIPT, "exec"), G)
surv, run_cv, cidx, boot_cindex = G["surv"], G["run_cv"], G["cidx"], G["boot_cindex"]
COLS = G["PRED_COLS"] + G["CLIN_COLS"]
from sksurv.metrics import integrated_brier_score
from sksurv.util import Surv
ref = json.load(open(f"{ROOT}/clean_cd/v3_outcomes/paper_numbers.json"))
res = {"outcomes_version": "v3", "n_rows": int(len(surv))}

# ---------------------------------------------------------------- 2. IBS CI (surgery)
r, (oof, e, t, pid, mod, grid, S, sub) = run_cv(surv, COLS, "surgery", want_surv=True)
assert abs(r["combined"]["pooled"] - ref["stage2"]["surgery"]["combined"]["combined"]["pooled"]) < 1e-9
times = grid[(grid > t.min()) & (grid < t.max())]
keep = [i for i, u in enumerate(grid) if u in times]
y = Surv.from_arrays(e, t)
ibs = float(integrated_brier_score(y, y, S[:, keep], times))
assert abs(ibs - ref["calibration"]["surgery"]["ibs"]) < 1e-9, (ibs, ref["calibration"]["surgery"]["ibs"])
print(f"IBS surgery {ibs:.5f} (reproduces paper_numbers.json)")
rng = np.random.default_rng(42); up = np.unique(pid); ix = {p: np.where(pid == p)[0] for p in up}; vals = []
for b in range(1000):
    s = np.concatenate([ix[p] for p in rng.choice(up, len(up))])
    tb, eb = t[s], e[s]
    m = (times > tb.min()) & (times < tb.max())
    yb = Surv.from_arrays(eb, tb)
    vals.append(float(integrated_brier_score(yb, yb, S[s][:, np.array(keep)[m]], times[m])))
ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
res["ibs_surgery"] = {"ibs": ibs, "ci95": ci, "n_boot": 1000, "method": "patient-cluster bootstrap of the IBS on the OOF survival curves of paper_numbers.py run_cv"}
print(f"IBS surgery CI {ci[0]:.4f}-{ci[1]:.4f}")

# ---------------------------------------------------------------- 1. surgery cutoff 2025-09-15
o = pd.read_sql('SELECT accession_number, date, "time_to_1.1" t11, Time_to_death FROM outcomes',
                sqlite3.connect("file:/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db?mode=ro", uri=True))
for c in ("t11", "Time_to_death"): o[c] = pd.to_numeric(o[c], errors="coerce")
o["scan"] = pd.to_datetime(o.date, utc=True).dt.tz_localize(None).dt.normalize()
b = surv.merge(o.drop_duplicates("accession_number"), on="accession_number", how="left")
assert len(b) == len(surv) and b.scan.notna().all()
fu = (pd.Timestamp("2025-09-15") - b.scan).dt.days / 365.25
death = b.Time_to_death.where(b.Time_to_death > 0)
end = np.minimum(fu, 10.0); end = np.where(death.notna() & (death < end), death, end)
ev = (b.t11 > 0) & (b.t11 <= end)
b["event_surgery"] = ev.astype(int); b["duration_surgery"] = np.where(ev, b.t11, end)
cut = {}
for tag, d in (("baseline_v3", surv), ("cutoff_2025_09_15", b)):
    cut[tag] = {}
    for fs, cols in (("combined", COLS), ("imaging_only", G["PRED_COLS"]), ("clinical_only", G["CLIN_COLS"])):
        rr, _ = run_cv(d, cols, "surgery")
        cut[tag][fs] = {"c_index": rr["combined"]["pooled"], "ci": rr["combined"]["ci"], "events": rr["events"], "n": rr["n"]}
    print(tag, {k: (round(v["c_index"], 4), v["events"]) for k, v in cut[tag].items()})
assert abs(cut["baseline_v3"]["combined"]["c_index"] - ref["stage2"]["surgery"]["combined"]["combined"]["pooled"]) < 1e-9
res["cutoff_sensitivity_surgery"] = cut
json.dump(res, open(OUT, "w"), indent=1)
print("written", OUT)
