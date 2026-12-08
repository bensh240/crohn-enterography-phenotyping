"""a7 (10 Nov 2026): independent re-check of the main surgery numbers from the STORED out-of-fold risks.

READ-ONLY: reads stage2_oof_risk_all.csv and the Stage-2 table, refits nothing, writes nothing (prints JSON).
Recomputes Harrell C, the patient-clustered bootstrap CI (stage2_common.boot_ci, seed 42) and the paired deltas
(stage2_common.paired_delta) for the five feature sets, and compares each with the stored nested_full_img_stage2.json.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
from stage2_common import (OUT_DIR, COHORT, OUTCOMES_VERSION, PRED_ROOT, load_surv, outcome_arrays, cidx, boot_ci,  # noqa: E402
                           paired_delta)

assert OUTCOMES_VERSION == "v3" and COHORT == "all"
raw = load_surv()
oof = pd.read_csv(f"{PRED_ROOT}/stage2_oof_risk_all.csv")
norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
assert (norm(oof.accession_number).to_numpy() == raw.accession_number.to_numpy()).all()
REF = json.load(open(f"{OUT_DIR}/nested_full_img_stage2.json"))["surgery"]
e, t = outcome_arrays(raw, "surgery")
assert (np.isfinite(t) & (t > 0)).all()
g = raw.patient_id.astype(str).to_numpy()
out = {"n": int(len(e)), "events": int(e.sum()), "patients": int(len(set(g))), "models": {}, "paired": {}}
for k in ("combined9", "imaging9", "clinical", "clinical_enriched", "combined9_enriched"):
    r = oof[f"risk_surgery_{k}"].to_numpy()
    c, ci = cidx(e, t, r), boot_ci(e, t, r, g)
    out["models"][k] = {"c": c, "ci": ci, "stored_c": REF[k]["pooled"], "stored_ci": REF[k]["ci"],
                        "match": bool(abs(c - REF[k]["pooled"]) < 1e-9 and np.allclose(ci, REF[k]["ci"], atol=1e-9))}
for a, b in (("combined9", "clinical"), ("combined9_enriched", "clinical_enriched")):
    d = paired_delta(e, t, oof[f"risk_surgery_{a}"].to_numpy(), oof[f"risk_surgery_{b}"].to_numpy(), g)
    s = REF["paired"][f"{a}_minus_{b}"]["all"]
    out["paired"][f"{a}_minus_{b}"] = {"delta": d["delta"], "ci": d["ci"], "stored_delta": s["delta"], "stored_ci": s["ci"],
                                       "match": bool(abs(d["delta"] - s["delta"]) < 1e-9 and np.allclose(d["ci"], s["ci"], atol=1e-9))}
print("A7JSON " + json.dumps(out))
