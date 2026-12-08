"""A5 for the ENRICHED primary model (11 Nov 2026; S2_PRIMARY=enriched, cohort labfix): the same analysis as
a5_nnunet_sensitivity.py with combined9 = 9 findings + 13 clinical + 96 laboratory / medication columns. Original text:
A5: surgery C without ALL Stage-2 examinations of the patients linked to the 20 nnU-Net fine-tuning cases.
(1) Fully nested: STORED OOF risk (predictions/nested_full_img/stage2_oof_risk_all.csv, risk_surgery_combined9 =
    9 findings + 13 clinical); no refit of anything. Gate: pooled C and its CI (boot_ci, seed 42) = nested_full_img_stage2.json.
(2) loco_A (centre A withheld): per-row risks are NOT stored (heldout_stage2.py keeps only the JSON), so the
    deterministic Stage-2 Coxnet of heldout_stage2.py is re-fit (same code path, stored Stage-1 predictions, no Stage-1
    refit) for surgery/combined9 only. Gate: C on G = heldout_full_loco_A.json (< 1e-9).
Exclusion = evaluation only (the Cox fits are unchanged). CI: patient-clustered bootstrap, 1,000 resamples, seed 0
(also seed 42 for comparison). READ-ONLY; writes r2_audit/a5_nnunet_sensitivity_enriched_<cohort>.json.
  S2_PRIMARY=enriched CROHN_COHORT=labfix NFULL_N_JOBS=1 CROHN_OUTCOMES_VERSION=v3 python a5_nnunet_sensitivity_enr.py"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
from stage2_common import (SYN, OUT_DIR, COHORT, OUTCOMES_VERSION, PRED_ROOT, P9, C, load_surv, outcome_arrays,  # noqa: E402
                           design, fit_predict, cidx, boot_ci, oof_csv, ENRICHED_PRIMARY)
from common import NNUNET_RAW, OUT, SPLIT, pid, write_json  # noqa: E402

assert OUTCOMES_VERSION == "v3" and COHORT in ("all", "labfix") and ENRICHED_PRIMARY and len(C) == 109
NAME = f"a5_nnunet_sensitivity_enriched_{COHORT}.json"
if os.path.exists(f"{OUT}/{NAME}"):
    sys.exit(f"REFUSE: {NAME} exists")


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


# nnU-Net patients (19 found in the split table; the 20th case is a UC exam outside the split table)
cases = [os.path.basename(p)[1:-len("_0000.nii.gz")] for p in glob.glob(f"{NNUNET_RAW}/images*/*_0000.nii.gz")]
assert len(cases) == 20
t = pd.read_csv(SPLIT, low_memory=False, usecols=["accession_number", "patient_id"])
t["accession_number"] = norm(t.accession_number); t["patient_id"] = pid(t.patient_id)
P = set(t.loc[t.accession_number.isin(cases), "patient_id"])
assert len(P) == 19, len(P)

raw = load_surv().reset_index(drop=True)
raw["accession_number"] = norm(raw.accession_number)
raw["pid"] = pid(raw.patient_id)
drop = raw.pid.isin(P).to_numpy()
res = {"n_patients_excluded": len(P), "n_stage2_rows_excluded": int(drop.sum()),
       "n_stage2_patients_excluded": int(raw.loc[drop, "pid"].nunique())}


def block(e, t_, r, g, keep):
    out = {}
    for name, m in (("all", np.ones_like(keep)), ("excl_nnunet_patients", keep)):
        out[name] = {"n": int(m.sum()), "events": int(e[m].sum()), "n_patients": int(len(np.unique(g[m]))),
                     "c": cidx(e[m], t_[m], r[m]), "ci_seed0": boot_ci(e[m], t_[m], r[m], g[m], seed=0),
                     "ci_seed42": boot_ci(e[m], t_[m], r[m], g[m], seed=42)}
    out["delta_c"] = out["excl_nnunet_patients"]["c"] - out["all"]["c"]
    out["excluded"] = {"n": int((~keep).sum()), "events": int(e[~keep].sum())}
    return out


# (1) fully nested, stored OOF risk
oof = pd.read_csv(oof_csv())
assert (norm(oof.accession_number).to_numpy() == raw.accession_number.to_numpy()).all()
REF = json.load(open(f"{OUT_DIR}/nested_full_img_stage2.json"))["surgery"]["combined9"]
e, tt = outcome_arrays(raw, "surgery")
ok = np.isfinite(tt) & (tt > 0)
assert ok.all()
r = oof["risk_surgery_combined9"].to_numpy()
g = raw.patient_id.astype(str).to_numpy()
c_all = cidx(e, tt, r)
assert abs(c_all - REF["pooled"]) < 1e-9, (c_all, REF["pooled"])
ci42 = boot_ci(e, tt, r, g)                              # same call as summarize() -> must equal the stored CI
assert np.allclose(ci42, REF["ci"], atol=1e-12), (ci42, REF["ci"])
res["nested"] = {"source": f"{oof_csv()}:risk_surgery_combined9", "n_clinical_columns": len(C),
                 "gate": {"ref_c": REF["pooled"], "ref_ci": REF["ci"], "reproduced_c": c_all, "reproduced_ci_seed42": ci42},
                 **block(e, tt, r, g, ~drop)}
res["nested"]["by_modality_excl"] = {m: {"n": int(((raw.modality == m).to_numpy() & ~drop).sum()),
                                         "c": cidx(e[(raw.modality == m).to_numpy() & ~drop], tt[(raw.modality == m).to_numpy() & ~drop],
                                                   r[(raw.modality == m).to_numpy() & ~drop])} for m in ("mr", "ct")}
print(json.dumps(res["nested"]["gate"]), res["nested"]["all"]["c"], res["nested"]["excl_nnunet_patients"]["c"])

# (2) loco_A: re-fit of the deterministic Stage-2 Cox (heldout_stage2.py code path), surgery / combined9 only
EXP = "loco_A"
HOLD = f"{SYN}/data_heldout_full/{EXP}"
PRED = f"{SYN}/predictions/heldout_full_img/{EXP}"
REFL = json.load(open(f"{OUT_DIR}/heldout_full_{EXP}.json"))["surgery"]


def preds(role):
    v = pd.concat([d for d in (pd.read_csv(f"{PRED}/{role}_{m}.csv") for m in ("mr", "ct")) if len(d)])
    v["accession_number"] = norm(v.accession_number)
    assert v.accession_number.is_unique
    return v[["accession_number"] + [f"pred_{x}" for x in
              ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi", "ileum_stenosis",
               "ileum_pre_stenotic_dil", "ileum_comb_sign", "ileum_fistula", "colon_inflammation", "ileum_mesenteric_edema"]]]


G = set(norm(pd.read_csv(f"{HOLD}/heldout.csv", dtype=str).accession_number))
EXCL = set(norm(pd.read_csv(f"{HOLD}/excluded.csv", dtype=str).accession_number))
raw["grp"] = np.where(raw.accession_number.isin(G), "G", np.where(raw.accession_number.isin(EXCL), "excl", "pool"))
fold = raw["fold"].astype(int)
parts = [raw[(raw.grp == "pool") & (fold == j)].merge(preds(f"inner_{j}"), on="accession_number", how="left",
                                                       validate="one_to_one").set_axis(raw.index[(raw.grp == "pool") & (fold == j)])
         for j in range(5)]
tr = pd.concat(parts)
te = raw[raw.grp == "G"].merge(preds("outer"), on="accession_number", how="left", validate="one_to_one").set_axis(
    raw.index[raw.grp == "G"])
etr, ttr = outcome_arrays(tr, "surgery"); ete, tte = outcome_arrays(te, "surgery")
oktr, okte = np.isfinite(ttr) & (ttr > 0), np.isfinite(tte) & (tte > 0)
rl, nz, _ = fit_predict(design(tr, P9 + C)[oktr], etr[oktr], ttr[oktr], design(te, P9 + C)[okte])
el, tl = ete[okte], tte[okte]
gl = te[okte].patient_id.astype(str).to_numpy()
cl = cidx(el, tl, rl)
assert abs(cl - REFL["combined9"]["pooled"]) < 1e-9 and nz == REFL["combined9"]["nnz"], (cl, REFL["combined9"]["pooled"], nz)
keep_l = ~te[okte].pid.isin(P).to_numpy()
res["loco_A"] = {"source": "re-fit of heldout_stage2.py Stage-2 Coxnet (surgery, combined9) on stored Stage-1 predictions",
                 "gate": {"ref_c": REFL["combined9"]["pooled"], "ref_ci": REFL["combined9"]["ci"], "reproduced_c": cl,
                          "nnz": nz, "n": int(okte.sum()), "events": int(el.sum())},
                 "nnunet_patients_in_G": int(te[okte].loc[~keep_l, "pid"].nunique()),
                 "nnunet_patients_in_pool": int(raw.loc[(raw.grp == "pool") & raw.pid.isin(P), "pid"].nunique()),
                 **block(el, tl, rl, gl, keep_l)}
print(json.dumps(res, indent=1))
write_json(NAME, res)
