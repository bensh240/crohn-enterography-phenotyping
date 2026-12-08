"""case_series_nested.py - discordant-case series of the supplement, recomputed on the fully nested analysis
(28 Oct 2026), with the explicit rule of update_v3/scripts/case_series_v3.py:
  population   held-out = studies of the production Stage-1 test split in the prediction cohort (gate: 471)
  risk         fully nested OOF Cox risk (combined9), standardized over the 5,148 cohort risks (mean / sample SD);
               tertiles = cohort tertiles (pd.qcut, as revx_A43 and Fig. 5b)
  probs        fully nested outer-fold Stage-1 probabilities (the outer model that did not see the study)
  missed       LOW tertile, surgery within 3 years: the three lowest risks
  false alarm  HIGH tertile, surgery-free with at least 5 years of follow-up: the three highest risks
  CROHN_OUTCOMES_VERSION=v3 python revision_extra/case_series_nested.py      (argus01, CPU)
Writes clean_cd/v3_outcomes/fig_r1/case_series_nested.json (no identifiers; refuses to overwrite).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nested_full"))
from stage2_common import SYN, OUT_DIR, COHORT, OUTCOMES_VERSION, LAB10, PRED_ROOT, load_surv, outcome_arrays, oof_csv  # noqa

assert OUTCOMES_VERSION == "v3" and COHORT in ("all", "labfix")
OUT = f"{OUT_DIR}/fig_r1/case_series_nested.json"
if os.path.exists(OUT):
    sys.exit(f"REFUSE: {OUT} exists")


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


raw = load_surv().reset_index(drop=True)
oof = pd.read_csv(oof_csv())
assert (oof.accession_number.astype(str).to_numpy() == raw.accession_number.to_numpy()).all()
e, t = outcome_arrays(raw, "surgery")
assert np.isfinite(t).all() and (t > 0).all()
k = pd.DataFrame({"acc": norm(raw.accession_number), "mod": raw.modality.to_numpy(), "e": e == 1, "t": t,
                  "risk": oof.risk_surgery_combined9.to_numpy()})
k["z"] = (k.risk - k.risk.mean()) / k.risk.std()
k["tertile"] = pd.qcut(k.risk, 3, labels=["LOW", "MEDIUM", "HIGH"]).astype(str)
test_acc = set(norm(pd.read_csv(f"{SYN}/data_clean_cd/test.csv", low_memory=False).accession_number))
te = k[k.acc.isin(test_acc)]
assert len(te) == 471, len(te)
outer = pd.concat([pd.read_csv(f"{PRED_ROOT}/outer_{j}/outer_{m}.csv") for j in range(5) for m in ("mr", "ct")])
outer["accession_number"] = norm(outer.accession_number)
outer = outer.set_index("accession_number")
assert outer.index.is_unique
pool_m = te[(te.tertile == "LOW") & te.e & (te.t <= 3.0)]
pool_f = te[(te.tertile == "HIGH") & ~te.e & (te.t >= 5.0)]


def rows(sel, tag0):
    return [{"case": f"F{tag0 + i}", "modality": "MRE" if r["mod"] == "mr" else "CTE", "z": float(r.z),
             "time": float(r.t), "event": bool(r.e), "tertile": r.tertile,
             "probs": {l: float(outer.loc[r.acc, f"pred_{l}"]) for l in LAB10}}
            for i, (_, r) in enumerate(sel.iterrows())]


res = {"rule": __doc__.split("  CROHN")[0].strip(), "n_test_in_prediction_cohort": int(len(te)),
       "pool_missed": int(len(pool_m)), "pool_false_alarm": int(len(pool_f)),
       "missed": rows(pool_m.nsmallest(3, "risk"), 1), "false_alarms": rows(pool_f.nlargest(3, "risk"), 4)}
json.dump(res, open(OUT, "w"), indent=1)
for r in res["missed"] + res["false_alarms"]:
    print(r["case"], r["modality"], f"{r['z']:+.2f}", f"{r['time']:.1f} y", "event" if r["event"] else "event-free",
          [(a, round(b, 2)) for a, b in sorted(r["probs"].items(), key=lambda x: -x[1])[:4]])
print("pools:", res["pool_missed"], res["pool_false_alarm"], "WROTE", OUT)
