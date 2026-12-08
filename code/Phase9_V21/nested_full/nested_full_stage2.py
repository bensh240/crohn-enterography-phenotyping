"""nested_full_stage2.py - Stage 2 of the FULLY nested end-to-end evaluation (D1 + D2 + D3), npj DM revision.

Stage 1 = the 25 image-only, cold-start (DINOv3 only) models of submit_nested_full_train.sh.
For each outer fold k (shipped fold column): the production Coxnet recipe (stage2_common.py, unchanged) is fit on
the survival rows of folds != k with features from the inner models (k, j), and scores fold k with features from the
outer model k. No Stage-1 model that produced a training feature for outer fold k has seen fold k; the model that
produced fold k's test features has not seen fold k either. Pooled out-of-fold Harrell C, patient-clustered bootstrap.

Feature sets: PRIMARY (D3) 9 shared findings: imaging9, clinical (13), combined9 (22).
              SENSITIVITY 10 findings (CT DWI head output included, trained with the CT DWI loss masked):
              imaging10, combined10 (23).
              Enriched comparator (as nestedcv_enriched_cd.py, cap 5-40): clinical_enriched (13 + labs + meds),
              combined9_enriched, combined10_enriched; scopes all rows and MR-only refit.
References on the same rows (existing features, for paired deltas only): production A2 combined10 (paper v3 0.764)
and the submitted cross-fitted nested combined10 (0.756), plus their combined9.
Also: detection macro-AUC of the 5 outer models on their held-out folds (MR 10 findings, CT 9).

Argus01, crohn_vlm, CPU (~30-40 min):  CROHN_OUTCOMES_VERSION=v3 [CROHN_COHORT=all] python nested_full/nested_full_stage2.py
Writes clean_cd/v3_outcomes[/cohort]/nested_full_img_stage2.json and
predictions/nested_full_img/stage2_oof_risk_<cohort>.csv (refuses to overwrite unless NFULL_OVERWRITE=1).
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_common import (SYN, OUT_DIR, OUTCOMES_VERSION, COHORT, LAB10, P10, P9, C, OUTCOMES, PRED_ROOT,  # noqa: E402
                           load_surv, enriched_cols, design, outcome_arrays, fit_predict, summarize,
                           paired_delta, nested_designs, load_nested_preds, cidx, boot_ci, oof_csv)

warnings.filterwarnings("ignore")
OUT = f"{OUT_DIR}/nested_full_img_stage2.json"
OOF_CSV = oof_csv()
os.makedirs(os.path.dirname(OOF_CSV), exist_ok=True)
if os.environ.get("NFULL_PRED_ROOT"):            # assembly test: never write next to the real results
    OUT, OOF_CSV = f"{PRED_ROOT}/TEST_stage2.json", f"{PRED_ROOT}/TEST_oof.csv"
for f in (OUT, OOF_CSV):
    if os.path.exists(f) and os.environ.get("NFULL_OVERWRITE") != "1":
        sys.exit(f"REFUSE: {f} exists")

raw = load_surv().reset_index(drop=True)
ENR = enriched_cols(raw)
designs = nested_designs(raw)
print(f"survival rows {len(raw)} ({(raw.modality == 'mr').sum()} MR, {(raw.modality == 'ct').sum()} CT), "
      f"{raw.patient_id.nunique()} patients; all rows covered by nested predictions; "
      f"{len(ENR)} enriched columns", flush=True)

FS = {"imaging9": P9, "clinical": C, "combined9": P9 + C, "imaging10": P10, "combined10": P10 + C,
      "clinical_enriched": C + ENR, "combined9_enriched": P9 + C + ENR, "combined10_enriched": P10 + C + ENR}


def nested_oof(cols, o, rows_mask=None):
    """OOF risk over raw rows (NaN where duration invalid or outside rows_mask) + nnz per fold."""
    r = pd.Series(np.nan, index=raw.index); nnz = []
    for k, (tr, te) in designs.items():
        if rows_mask is not None:
            tr, te = tr[rows_mask[tr.index]], te[rows_mask[te.index]]
        etr, ttr = outcome_arrays(tr, o); ete, tte = outcome_arrays(te, o)
        oktr = np.isfinite(ttr) & (ttr > 0); okte = np.isfinite(tte) & (tte > 0)
        Xtr, Xte = design(tr, cols)[oktr], design(te, cols)[okte]
        pr, nz, _ = fit_predict(Xtr, etr[oktr], ttr[oktr], Xte)
        r.loc[te.index[okte]] = pr; nnz.append(nz)
    return r, nnz


def reference_oof(src, cols, o):
    """same recipe on the EXISTING (non-nested) Stage-1 features, shipped folds: production A2 or the cross-fit."""
    if src == "production":
        v = pd.read_csv(f"{SYN}/predictions/a2_cd_all.csv")
    else:
        v = pd.concat([pd.read_csv(f"{SYN}/predictions/nestedcv_cd/fold_{k}/a2_{m}_test.csv")
                       for k in range(5) for m in ("mr", "ct")])
    v["accession_number"] = v["accession_number"].astype(str)
    d = raw[["accession_number", "fold", f"event_{o}", f"duration_{o}"] + C].merge(
        v[["accession_number"] + P10].drop_duplicates("accession_number"), on="accession_number", how="left",
        validate="one_to_one").set_axis(raw.index)
    assert not d[P10].isna().values.any(), f"{src}: survival rows without features"
    e, t = outcome_arrays(d, o); ok = np.isfinite(t) & (t > 0)
    f = d["fold"].astype(int).to_numpy(); X = design(d, cols)
    r = pd.Series(np.nan, index=raw.index)
    for k in range(5):
        tr, te = ok & (f != k), ok & (f == k)
        r[te] = fit_predict(X[tr], e[tr], t[tr], X[te])[0]
    return r


res = {"config": {
    "design": "fully nested: per outer fold k, Cox fit on inner cross-fitted features of folds != k "
              "(inner models (k, j) trained on folds not in {k, j}), evaluated on outer model k's predictions of fold k",
    "stage1": "train_mil_v21.py v21c token+FiLM --modality both, --warm-start '' (DINOv3 pretrained only), "
              "--no-clinical, --mask-ct-dwi, --epochs 40 --patience 5; 25 models (nested_full/models.tsv)",
    "stage2": "production Coxnet recipe unchanged (NaN->0, per-fold z-score, l1_ratio 0.5, alpha rule 5-15 nnz, "
              "5-40 when >30 features)",
    "outcomes_version": OUTCOMES_VERSION, "cohort": COHORT,
    "bootstrap": "1000 patient-clustered resamples, RandomState(42) per estimate; paired deltas on identical rows",
    "primary": "combined9 (9 shared findings + 13 clinical); sensitivity combined10"}}

# ---------------- Stage-1 detection of the 5 outer models on their held-out folds
det = {}
for subtype in ("all", "CD"):
    pooled = []
    det[subtype] = {"per_fold": []}
    for k in range(5):
        te = pd.read_csv(f"{SYN}/data_clean_cd_cv5/fold_{k}/test.csv", low_memory=False)
        te["accession_number"] = te["accession_number"].astype(str)
        if subtype == "CD":
            te = te[te["IBD_subtype"].astype(str).str.upper() == "CD"]
        m = te.merge(load_nested_preds(k, "outer"), on="accession_number", how="inner", validate="one_to_one")
        m["outer_fold"] = k
        pooled.append(m)
        row = {"fold": k}
        for mod in ("mr", "ct"):
            mm = m[m.modality == mod]
            labs = [l for l in LAB10 if not (mod == "ct" and l == "ileum_dwi")]
            a = [roc_auc_score(mm[l].astype(int), mm[f"pred_{l}"]) for l in labs if mm[l].nunique() > 1]
            row[mod] = {"n": int(len(mm)), "macro_auc": float(np.mean(a))}
        det[subtype]["per_fold"].append(row)
    pm = pd.concat(pooled)
    for mod in ("mr", "ct"):
        mm = pm[pm.modality == mod].reset_index(drop=True)
        labs = [l for l in LAB10 if not (mod == "ct" and l == "ileum_dwi")]
        per = {l: float(roc_auc_score(mm[l].astype(int), mm[f"pred_{l}"])) for l in labs}
        g = mm.patient_id.astype(str).to_numpy(); u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}
        rng = np.random.RandomState(42); bs = []
        for _ in range(1000):
            kk = np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)])
            s = mm.iloc[kk]
            a = [roc_auc_score(s[l].astype(int), s[f"pred_{l}"]) for l in labs if s[l].nunique() > 1]
            bs.append(np.mean(a))
        det[subtype][mod] = {"n": int(len(mm)), "patients": int(len(u)), "macro_auc": float(np.mean(list(per.values()))),
                             "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "per_label": per}
        print(f"detection [{subtype}] {mod}: macro-AUC {det[subtype][mod]['macro_auc']:.4f} {det[subtype][mod]['ci']} "
              f"(n={len(mm)})", flush=True)
res["detection_outer_models"] = det

# ---------------- Stage 2
oof = raw[["accession_number", "patient_id", "modality", "fold"]].copy()
for o in OUTCOMES:
    e_all, t_all = outcome_arrays(raw, o)
    ok = np.isfinite(t_all) & (t_all > 0)
    e, t = e_all[ok], t_all[ok]
    sub = raw.loc[ok]
    pid = sub.patient_id.astype(str).to_numpy(); mod = sub.modality.to_numpy(); fold = sub["fold"].astype(int).to_numpy()
    risks, out = {}, {"n": int(ok.sum()), "events": int(e.sum())}
    for fs, cols in FS.items():
        r, nnz = nested_oof(cols, o)
        assert r[ok].notna().all() and r[~ok].isna().all()
        risks[fs] = r[ok].to_numpy()
        out[fs] = summarize(e, t, risks[fs], pid, mod, fold); out[fs]["nnz_per_fold"] = nnz
        oof[f"risk_{o}_{fs}"] = r
    # MR-only refit of the enriched comparison (labs/meds exist for MR with a clinical record)
    mr_mask = pd.Series(raw.modality.eq("mr").to_numpy(), index=raw.index)
    sm = mod == "mr"
    out["mr_only_refit"] = {}
    mr_r = {}
    for fs in ("clinical", "combined9", "combined10", "clinical_enriched", "combined9_enriched", "combined10_enriched"):
        r, _ = nested_oof(FS[fs], o, rows_mask=mr_mask)
        mr_r[fs] = r[ok].to_numpy()[sm]
        out["mr_only_refit"][fs] = {"pooled": cidx(e[sm], t[sm], mr_r[fs]),
                                    "ci": boot_ci(e[sm], t[sm], mr_r[fs], pid[sm]),
                                    "n": int(sm.sum()), "events": int(e[sm].sum())}
    for src in ("production", "nested_cf"):
        for fs in ("combined10", "combined9"):
            rr = reference_oof(src, FS[fs], o)[ok].to_numpy()
            risks[f"ref_{src}_{fs}"] = rr
            out[f"ref_{src}_{fs}"] = {"pooled": cidx(e, t, rr), "ct": cidx(e[mod == "ct"], t[mod == "ct"], rr[mod == "ct"]),
                                      "mr": cidx(e[mod == "mr"], t[mod == "mr"], rr[mod == "mr"])}
    pairs = [("combined9", "clinical"), ("combined10", "clinical"), ("combined9", "combined10"),
             ("imaging9", "imaging10"), ("combined9_enriched", "clinical_enriched"),
             ("combined9", "ref_production_combined10"), ("combined9", "ref_nested_cf_combined10"),
             ("combined9", "ref_production_combined9"), ("combined10", "ref_production_combined10")]
    out["paired"] = {}
    for a, b in pairs:
        pdlt = {"all": paired_delta(e, t, risks[a], risks[b], pid)}
        for m in ("mr", "ct"):
            s = mod == m
            pdlt[m] = paired_delta(e[s], t[s], risks[a][s], risks[b][s], pid[s])
        out["paired"][f"{a}_minus_{b}"] = pdlt
    out["paired"]["mr_only_refit_combined9_enriched_minus_clinical_enriched"] = paired_delta(
        e[sm], t[sm], mr_r["combined9_enriched"], mr_r["clinical_enriched"], pid[sm])
    out["paired"]["mr_only_refit_combined9_minus_clinical"] = paired_delta(
        e[sm], t[sm], mr_r["combined9"], mr_r["clinical"], pid[sm])
    res[o] = out
    p = out["paired"]["combined9_minus_clinical"]["all"]
    print(f"{o:9s} combined9 {out['combined9']['pooled']:.4f} {out['combined9']['ci']} | MR {out['combined9']['mr']['pooled']:.4f} "
          f"CT {out['combined9']['ct']['pooled']:.4f} | imaging9 {out['imaging9']['pooled']:.4f} | clinical "
          f"{out['clinical']['pooled']:.4f} | +img {p['delta']:+.4f} {p['ci']} | combined10 {out['combined10']['pooled']:.4f} "
          f"| ref prod10 {out['ref_production_combined10']['pooled']:.4f} cf10 {out['ref_nested_cf_combined10']['pooled']:.4f}",
          flush=True)
    json.dump(res, open(OUT, "w"), indent=2)

oof.to_csv(OOF_CSV, index=False)
print("WROTE ->", OUT, "and", OOF_CSV)
