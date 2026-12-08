"""s8_unified_vs_specialist.py (12 Nov 2026) - Supplementary Table S8 / Fig. 6b: Stage 2 with the ten finding probabilities
taken from the unified model versus from the two modality specialists; identical folds, clinical block and Cox recipe.
Stage-1 features are the SUBMITTED ones (as in the table; not retrained): unified = predictions/a2_cd_all.csv,
specialists = predictions/v21b_mr_cd_preds.csv + v21b_ct_cd_preds.csv. Stage 2 = section 8 of scripts/paper_numbers.py
(single-level 5-fold CV on the table's fold column, per-fold z-score, Coxnet), with the clinical block of
stage2_common (13 variables by default; 13 + 96 laboratory / medication columns when S2_PRIMARY=enriched) and its alpha
rule (5-15 non-zero coefficients, 5-40 when > 30 features; identical to paper_numbers.fit_fold for the default block).
Gate (default mode, cohort all): pooled / MRE / CTE C of both arms = paper_numbers.json (< 1e-9).
New: paired patient-clustered bootstrap CI of unified minus specialist on the same rows.
Read-only; writes OUT_DIR/revx_S8_unified_vs_specialist.json (refuses to overwrite).
  CROHN_OUTCOMES_VERSION=v3 [S2_PRIMARY=enriched CROHN_COHORT=labfix] python revision_extra/s8_unified_vs_specialist.py
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
from stage2_common import (SYN, OUT_DIR, COHORT, S2_PRIMARY, OUTCOMES_VERSION, P10, C, OUTCOMES, load_surv, design,  # noqa: E402
                           outcome_arrays, fit_predict, cidx, boot_ci, paired_delta)

warnings.filterwarnings("ignore")
assert OUTCOMES_VERSION == "v3" and COHORT in ("all", "labfix")
OUT = f"{OUT_DIR}/revx_S8_unified_vs_specialist.json"
if os.path.exists(OUT):
    sys.exit(f"REFUSE: {OUT} exists")
PRED = f"{SYN}/predictions"
raw = load_surv().reset_index(drop=True)


def attach(preds):                      # paper_numbers.attach_preds
    p = preds[["accession_number"] + P10].drop_duplicates("accession_number").copy()
    p["accession_number"] = p["accession_number"].astype(str)
    return raw.merge(p, on="accession_number", how="inner").reset_index(drop=True)


uni = attach(pd.read_csv(f"{PRED}/a2_cd_all.csv"))
spe = attach(pd.concat([pd.read_csv(f"{PRED}/v21b_mr_cd_preds.csv"), pd.read_csv(f"{PRED}/v21b_ct_cd_preds.csv")], ignore_index=True))
print(f"cohort {COHORT} primary {S2_PRIMARY} clinical columns {len(C)} | rows unified {len(uni)} specialist {len(spe)}", flush=True)
same_rows = len(uni) == len(spe) and (uni.accession_number.to_numpy() == spe.accession_number.to_numpy()).all()


def run_cv(df, cols, o):
    e, t = outcome_arrays(df, o)
    ok = np.isfinite(t) & (t > 0)
    X = design(df, cols)[ok]; e, t = e[ok], t[ok]
    sub = df.loc[ok].reset_index(drop=True)
    fold = sub["fold"].astype(int).to_numpy(); mod = sub.modality.to_numpy(); g = sub.patient_id.astype(str).to_numpy()
    oof = np.full(len(X), np.nan); fc = []; nnz = []
    for k in sorted(np.unique(fold)):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        oof[te], nz, _ = fit_predict(X[tr], e[tr], t[tr], X[te])
        fc.append(cidx(e[te], t[te], oof[te])); nnz.append(nz)
    r = {"n": int(len(X)), "events": int(e.sum()), "pooled": cidx(e, t, oof), "ci": boot_ci(e, t, oof, g),
         "fold_mean": float(np.mean(fc)), "fold_sd": float(np.std(fc, ddof=1)), "nnz_per_fold": nnz}
    for m in ("mr", "ct"):
        s = mod == m
        r[m] = {"n": int(s.sum()), "events": int(e[s].sum()), "pooled": cidx(e[s], t[s], oof[s]), "ci": boot_ci(e[s], t[s], oof[s], g[s])}
    return r, (oof, e, t, g, mod, sub.accession_number.to_numpy())


REF = None
if S2_PRIMARY == "clinical13" and COHORT == "all":
    REF = json.load(open(f"{OUT_DIR}/paper_numbers.json"))["stage2_unified_vs_specialist"]
res = {"config": {"cohort": COHORT, "primary": S2_PRIMARY, "n_clinical_columns": len(C), "features": "10 findings + clinical block",
                  "stage1": "submitted models (a2 unified; v21b MR and CT specialists)", "rows_identical": bool(same_rows)}}
for o in OUTCOMES:
    ru, pu = run_cv(uni, P10 + C, o)
    rs, ps = run_cv(spe, P10 + C, o)
    d = {"unified": ru, "specialist": rs, "delta_combined": ru["pooled"] - rs["pooled"],
         "delta_mr": ru["mr"]["pooled"] - rs["mr"]["pooled"], "delta_ct": ru["ct"]["pooled"] - rs["ct"]["pooled"]}
    if same_rows and (pu[5] == ps[5]).all():
        d["paired_unified_minus_specialist"] = {"all": paired_delta(pu[1], pu[2], pu[0], ps[0], pu[3])}
        for m in ("mr", "ct"):
            s = pu[4] == m
            d["paired_unified_minus_specialist"][m] = paired_delta(pu[1][s], pu[2][s], pu[0][s], ps[0][s], pu[3][s])
    if REF is not None:                                     # gate against the stored submitted-configuration values
        for arm, r in (("unified", ru), ("specialist", rs)):
            for key, v in (("combined", r["pooled"]), ("mr", r["mr"]["pooled"]), ("ct", r["ct"]["pooled"])):
                assert abs(v - REF[o][arm][key]["pooled"]) < 1e-9, (o, arm, key, v, REF[o][arm][key]["pooled"])
        d["gate"] = "reproduces paper_numbers.json"
    res[o] = d
    pd_ = d.get("paired_unified_minus_specialist", {}).get("all")
    print(f"{o:8s} unified {ru['pooled']:.4f} (MRE {ru['mr']['pooled']:.4f}, CTE {ru['ct']['pooled']:.4f}, fold SD {ru['fold_sd']:.4f}) | "
          f"specialists {rs['pooled']:.4f} (MRE {rs['mr']['pooled']:.4f}, CTE {rs['ct']['pooled']:.4f}) | delta {d['delta_combined']:+.4f} "
          f"{'' if pd_ is None else np.round(pd_['ci'], 4).tolist()}{' | GATE OK' if REF is not None else ''}", flush=True)
json.dump(res, open(OUT, "x"), indent=1, default=float)
print("WROTE", OUT)
