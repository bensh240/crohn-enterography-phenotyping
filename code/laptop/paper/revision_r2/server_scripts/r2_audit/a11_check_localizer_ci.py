"""15 Nov 2026, READ-ONLY check (prints only, writes nothing): which bootstrap interval belongs to the localizer-exclusion
row of the enriched primary model. Recomputes from the stored out-of-fold risks, independently of the stored JSON."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
sys.path.insert(0, "/path/to/data/Phase9_V21/revision_extra/r2_audit")
from stage2_common import OUT_DIR, COHORT, OUTCOMES_VERSION, C, load_surv, outcome_arrays, cidx, boot_ci, oof_csv, ENRICHED_PRIMARY
from common import NNUNET_RAW, SPLIT, pid
import inspect
assert OUTCOMES_VERSION == "v3" and COHORT == "labfix" and ENRICHED_PRIMARY and len(C) == 109
print("boot_ci signature:", inspect.signature(boot_ci))
norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
cases = [os.path.basename(p)[1:-len("_0000.nii.gz")] for p in glob.glob(f"{NNUNET_RAW}/images*/*_0000.nii.gz")]
t = pd.read_csv(SPLIT, low_memory=False, usecols=["accession_number", "patient_id"])
t["accession_number"] = norm(t.accession_number); t["patient_id"] = pid(t.patient_id)
P = set(t.loc[t.accession_number.isin(cases), "patient_id"])
raw = load_surv().reset_index(drop=True)
raw["accession_number"] = norm(raw.accession_number); raw["pid"] = pid(raw.patient_id)
drop = raw.pid.isin(P).to_numpy()
oof = pd.read_csv(oof_csv())
assert (norm(oof.accession_number).to_numpy() == raw.accession_number.to_numpy()).all()
REF = json.load(open(f"{OUT_DIR}/nested_full_img_stage2.json"))["surgery"]["combined9"]
e, tt = outcome_arrays(raw, "surgery")
r = oof["risk_surgery_combined9"].to_numpy(); g = raw.patient_id.astype(str).to_numpy()
print("cases", len(cases), "patients", len(P), "rows excluded", int(drop.sum()), "of", len(raw))
print("ALL   C %.4f | default boot_ci %s | stored CI %s" % (cidx(e, tt, r), np.round(boot_ci(e, tt, r, g), 4), np.round(REF["ci"], 4)))
k = ~drop
print("EXCL  n %d events %d C %.4f" % (k.sum(), int(e[k].sum()), cidx(e[k], tt[k], r[k])))
print("EXCL  default boot_ci   ", np.round(boot_ci(e[k], tt[k], r[k], g[k]), 4))
print("EXCL  boot_ci(seed=42)  ", np.round(boot_ci(e[k], tt[k], r[k], g[k], seed=42), 4))
print("EXCL  boot_ci(seed=0)   ", np.round(boot_ci(e[k], tt[k], r[k], g[k], seed=0), 4))
