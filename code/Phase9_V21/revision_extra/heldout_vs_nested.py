"""heldout_vs_nested.py (11 Nov 2026) - Supplementary Table S22: held-out versus fully nested discrimination on the same
test partition (surgery and the two secondary outcomes, combined model). Per production seed: the Stage-2 Cox of
prod_seeds_eval.py (fit on the dev rows, scored on the test rows; gate: C = heldout_full_prod_seeds.json, < 1e-9), the
stored fully nested OOF risk of the same rows, the paired patient-clustered bootstrap difference held-out minus nested,
and the Spearman correlation of the two risk scores. Read-only; writes OUT_DIR/revx_heldout_vs_nested.json (refuses to
overwrite). Works for the default and for the enriched primary model (env S2_PRIMARY / CROHN_COHORT).
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
from stage2_common import (SYN, OUT_DIR, COHORT, S2_PRIMARY, P10, P9, C, OUTCOMES, load_surv, design, outcome_arrays,  # noqa: E402
                           fit_predict, cidx, boot_ci, paired_delta, oof_csv)

warnings.filterwarnings("ignore")
OUT = f"{OUT_DIR}/revx_heldout_vs_nested.json"
if os.path.exists(OUT):
    sys.exit(f"REFUSE: {OUT} exists")
norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
PRED = f"{SYN}/predictions/heldout_full_img/prod"
REF = json.load(open(f"{OUT_DIR}/heldout_full_prod_seeds.json"))
split = {s: set(norm(pd.read_csv(f"{SYN}/data_clean_cd/{s}.csv", low_memory=False).accession_number)) for s in ("train", "val", "test")}
raw = load_surv().reset_index(drop=True)
raw["accession_number"] = norm(raw.accession_number)
oof = pd.read_csv(oof_csv())
assert (norm(oof.accession_number).to_numpy() == raw.accession_number.to_numpy()).all()
for o in OUTCOMES:
    raw[f"nested_{o}"] = oof[f"risk_{o}_combined9"].to_numpy()
raw["part"] = np.where(raw.accession_number.isin(split["test"]), "test",
                       np.where(raw.accession_number.isin(split["train"] | split["val"]), "dev", "none"))
res = {"config": {"cohort": COHORT, "primary": S2_PRIMARY, "n_clinical_columns": len(C)}, "per_seed": {}, "nested_on_test": {}}
for sd in (42, 43, 44):
    P = {s: pd.concat([pd.read_csv(f"{PRED}/seed_{sd}_{s}_{m}.csv") for m in ("mr", "ct")]) for s in ("train", "val", "test")}
    for v in P.values():
        v["accession_number"] = norm(v.accession_number)
    feats = pd.concat([P["train"], P["val"]])[["accession_number"] + P10]
    dev = raw[raw.part == "dev"].merge(feats, on="accession_number", how="left", validate="one_to_one")
    tst = raw[raw.part == "test"].merge(P["test"][["accession_number"] + P10], on="accession_number", how="left", validate="one_to_one")
    assert not dev[P10].isna().values.any() and not tst[P10].isna().values.any()
    res["per_seed"][sd] = {}
    for o in OUTCOMES:
        ed, td = outcome_arrays(dev, o); et, tt = outcome_arrays(tst, o)
        okd, okt = np.isfinite(td) & (td > 0), np.isfinite(tt) & (tt > 0)
        e, t = et[okt], tt[okt]; g = tst.patient_id.astype(str).to_numpy()[okt]
        rk = fit_predict(design(dev, P9 + C)[okd], ed[okd], td[okd], design(tst, P9 + C)[okt])[0]
        rn = tst[f"nested_{o}"].to_numpy()[okt]
        c = cidx(e, t, rk)
        assert abs(c - REF["per_seed"][str(sd)]["stage2"][o]["combined9"]["pooled"]) < 1e-9, (sd, o, c)        # gate
        res["per_seed"][sd][o] = {"n": int(okt.sum()), "events": int(e.sum()), "c_heldout": c, "c_nested": cidx(e, t, rn),
                                  "heldout_minus_nested": paired_delta(e, t, rk, rn, g),
                                  "spearman": float(pd.Series(rk).corr(pd.Series(rn), method="spearman"))}
        if sd == 42:
            res["nested_on_test"][o] = {"c": cidx(e, t, rn), "ci": boot_ci(e, t, rn, g)}
        d = res["per_seed"][sd][o]
        print(f"seed {sd} {o:8s} held-out {c:.4f} nested {d['c_nested']:.4f} delta {d['heldout_minus_nested']['delta']:+.4f} "
              f"{np.round(d['heldout_minus_nested']['ci'], 4).tolist()} rho {d['spearman']:.3f}", flush=True)
json.dump(res, open(OUT, "x"), indent=1, default=float)
print("WROTE", OUT)
