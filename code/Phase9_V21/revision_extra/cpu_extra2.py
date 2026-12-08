"""cpu_extra2.py - analyses the rewrite needs on the NEW image-only Stage-1 features (npj DM revision, 25 Oct 2026).

  A23 (R4.10)  hazard ratios: ridge Cox (lifelines, penalizer 0.1, l1 0, robust SE clustered by patient), the
               recipe of scripts/paper_numbers.py section 7, on the full cohort. Image features = fully nested
               OUT-OF-FOLD predictions (each exam scored by the outer model that never saw its fold).
               Primary P9 + 13 clinical; sensitivity P10 + 13 clinical.
  A24 (R4.m6, R2.10) proportional-hazards tests: lifelines proportional_hazard_test (rank transform) on the same
               ridge fit, as scripts/review_analyses.py section B.
  A25 (R4.m2)  operating points: Youden threshold chosen on the VAL split, applied to the TEST split; sensitivity,
               specificity, PPV, NPV with patient-clustered bootstrap 95% CI (threshold fixed), per seed 42/43/44,
               confirmed CD and all, MRE and CTE.
  A26 (R2.8)   events per candidate variable for every Stage-2 feature set, all outcomes.
  A27 (R3.7, R4.3) repeated examinations: patients with >1 exam; distinct operations behind the exam-level
               surgical events (event date = study date + duration; events of one patient within 60 days = one
               operation; undated exams bound the count from both sides).
  A28 (R4.m3)  variable-level missingness of the continuous clinical inputs, from the raw outcomes table of
               epiirn_v0.0.7.db (the survival table is already imputed), by modality and has_clinical.

  CROHN_OUTCOMES_VERSION=v3 python revision_extra/cpu_extra2.py [--only A23,...] [--out-dir D]   (Argus01/02, CPU)
Writes clean_cd/v3_outcomes/revx_<A>.json (refuses to overwrite unless NFULL_OVERWRITE=1).
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

PH9 = "/path/to/code/Phase9_V21"
sys.path.insert(0, f"{PH9}/nested_full")
from stage2_common import (SYN, OUT_DIR, OUTCOMES_VERSION, LAB10, P10, P9, C, CLIN, OUTCOMES, load_surv,  # noqa: E402
                           enriched_cols, outcome_arrays, load_nested_preds)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--only", default="A23,A24,A25,A26,A27,A28")
ap.add_argument("--out-dir", default=OUT_DIR)
a = ap.parse_args()
TODO = a.only.replace(":", ",").split(",")


def out_path(x):
    return f"{a.out_dir}/revx_{x}.json"


for x in TODO:
    if os.path.exists(out_path(x)) and os.environ.get("NFULL_OVERWRITE") != "1":
        sys.exit(f"REFUSE: {out_path(x)} exists")


def save(x, obj):
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump({"config": {"outcomes_version": OUTCOMES_VERSION}, **obj}, open(out_path(x), "w"), indent=2, default=float)
    print(f"WROTE {x} -> {out_path(x)}", flush=True)


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


raw = load_surv().reset_index(drop=True)
raw["accession_number"] = norm(raw.accession_number)


def nested_oof_features():
    """each exam's 10 image probabilities from the outer model of its own fold (never saw that fold)."""
    v = pd.concat([load_nested_preds(k, "outer") for k in range(5)])
    v["accession_number"] = norm(v.accession_number)
    assert v.accession_number.is_unique
    d = raw.merge(v, on="accession_number", how="left", validate="one_to_one")
    assert not d[P10].isna().values.any(), "exams without nested OOF features"
    return d


def ridge_design(d, cols, o):
    X = d[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = (X - X.mean()) / X.std().replace(0, 1)
    X = X.loc[:, X.std() > 0]
    X["T"] = pd.to_numeric(d[f"duration_{o}"], errors="coerce")
    X["E"] = pd.to_numeric(d[f"event_{o}"], errors="coerce").fillna(0).astype(int)
    X["pid"] = d.patient_id.astype(str).values
    return X[X["T"] > 0].dropna(subset=["T"])


# ------------------------------------------------------------------ A23 hazard ratios, A24 PH tests
if "A23" in TODO or "A24" in TODO:
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test
    d = nested_oof_features()
    hr, ph = {}, {}
    for fs, cols in (("combined9", P9 + C), ("combined10", P10 + C)):
        hr[fs], ph[fs] = {}, {}
        for o in OUTCOMES:
            X = ridge_design(d, cols, o)
            cph = CoxPHFitter(penalizer=0.1, l1_ratio=0.0).fit(X, duration_col="T", event_col="E", cluster_col="pid", robust=True)
            s = cph.summary
            hr[fs][o] = {"n": int(len(X)), "events": int(X.E.sum()),
                         "terms": {f: {"source": "imaging" if f.startswith("pred_") else "clinical", "coef": float(s.loc[f, "coef"]),
                                       "hr": float(s.loc[f, "exp(coef)"]),
                                       "ci": [float(s.loc[f, "exp(coef) lower 95%"]), float(s.loc[f, "exp(coef) upper 95%"])],
                                       "p": float(s.loc[f, "p"])} for f in cols if f in s.index}}
            # PH test on the same ridge fit without the cluster column (as review_analyses.py)
            Xp = X.drop(columns=["pid"])
            cp = CoxPHFitter(penalizer=0.1, l1_ratio=0.0).fit(Xp, duration_col="T", event_col="E")
            tbl = proportional_hazard_test(cp, Xp, time_transform="rank").summary
            ph[fs][o] = {v: {"test_statistic": float(tbl.loc[v, "test_statistic"]), "p": float(tbl.loc[v, "p"])}
                         for v in tbl.index.get_level_values(0).unique()}
            top = sorted(hr[fs][o]["terms"].items(), key=lambda kv: -abs(kv[1]["coef"]))[:5]
            low = sorted(ph[fs][o].items(), key=lambda kv: kv[1]["p"])[:4]
            print(f"A23 {fs} {o}: " + " ".join(f"{k.replace('pred_', '').replace('clinical_', '')}={v['hr']:.2f}" for k, v in top), flush=True)
            print(f"A24 {fs} {o}: " + " ".join(f"{k.replace('pred_', '').replace('clinical_', '')} p={v['p']:.3g}" for k, v in low), flush=True)
    meta = {"features": "fully nested out-of-fold image probabilities (outer model of each fold) + 13 clinical",
            "model": "lifelines CoxPHFitter penalizer 0.1 l1_ratio 0, z-scored on the full cohort, robust SE clustered by patient"}
    if "A23" in TODO:
        save("A23", {"method": meta, "hazard_ratios": hr})
    if "A24" in TODO:
        save("A24", {"method": {**meta, "test": "Schoenfeld residuals, rank time transform, on the unclustered ridge fit"},
                     "ph_tests": ph})

# ------------------------------------------------------------------ A25 operating points with CI
if "A25" in TODO:
    from sklearn.metrics import roc_curve
    PROD = f"{SYN}/predictions/heldout_full_img/prod"
    split = {s: pd.read_csv(f"{SYN}/data_clean_cd/{s}.csv", low_memory=False) for s in ("val", "test")}
    for s in split.values():
        s["accession_number"] = norm(s.accession_number)

    def ops(y, p, cut):
        yh = p >= cut
        tp, fn = int((yh & (y == 1)).sum()), int((~yh & (y == 1)).sum())
        tn, fp = int((~yh & (y == 0)).sum()), int((yh & (y == 0)).sum())
        return [tp / max(1, tp + fn), tn / max(1, tn + fp), tp / max(1, tp + fp), tn / max(1, tn + fn)]

    res = {"method": "Youden threshold on the validation split, applied to the test split; 95% CI from 1,000 "
                     "patient-clustered bootstrap resamples of the test split (threshold fixed)", "per_seed": {}}
    for sd in (42, 43, 44):
        P = {s: pd.concat([pd.read_csv(f"{PROD}/seed_{sd}_{s}_{m}.csv") for m in ("mr", "ct")]) for s in ("val", "test")}
        for v in P.values():
            v["accession_number"] = norm(v.accession_number)
        r = {}
        for pop in ("all", "CD"):
            te = split["test"].merge(P["test"][["accession_number"] + P10], on="accession_number", validate="one_to_one")
            va = split["val"].merge(P["val"][["accession_number"] + P10], on="accession_number", validate="one_to_one")
            if pop == "CD":
                te, va = te[te.IBD_subtype.astype(str).str.upper() == "CD"], va[va.IBD_subtype.astype(str).str.upper() == "CD"]
            for mod in ("mr", "ct"):
                tm, vm = te[te.modality == mod], va[va.modality == mod]
                g = tm.patient_id.astype(str).to_numpy(); u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}
                blk = {"n": int(len(tm))}
                for l in [l for l in LAB10 if not (mod == "ct" and l == "ileum_dwi")]:
                    if tm[l].nunique() < 2 or vm[l].nunique() < 2:
                        continue
                    fpr, tpr, th = roc_curve(vm[l].astype(int), vm[f"pred_{l}"])
                    cut = float(th[np.argmax(tpr - fpr)])
                    y, p = tm[l].astype(int).to_numpy(), tm[f"pred_{l}"].to_numpy()
                    rng = np.random.RandomState(42); bs = []
                    for _ in range(1000):
                        kk = np.concatenate([ix[x] for x in rng.choice(u, len(u), replace=True)])
                        bs.append(ops(y[kk], p[kk], cut))
                    bs = np.array(bs); pt = ops(y, p, cut)
                    blk[l] = {"threshold_val": cut, "n_pos": int(y.sum()),
                              **{k: {"value": pt[i], "ci": [float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))]}
                                 for i, k in enumerate(("sens", "spec", "ppv", "npv"))}}
                r[f"{pop}_{mod}"] = blk
        res["per_seed"][sd] = r
        f = r["CD_mr"]["ileum_fistula"]
        print(f"A25 seed {sd} CD MR fistula: sens {f['sens']['value']:.2f} {np.round(f['sens']['ci'], 2).tolist()} "
              f"PPV {f['ppv']['value']:.2f} {np.round(f['ppv']['ci'], 2).tolist()}", flush=True)
    save("A25", res)

# ------------------------------------------------------------------ A26 EPV
if "A26" in TODO:
    ENR = enriched_cols(raw)
    sets = {"clinical": len(C), "imaging9": len(P9), "combined9": len(P9 + C), "combined10": len(P10 + C),
            "clinical_enriched": len(C + ENR), "combined9_enriched": len(P9 + C + ENR)}
    res = {"candidate_predictors": sets, "n_enriched_lab_med_columns": len(ENR)}
    mr_rec = (raw.modality == "mr") & (pd.to_numeric(raw.has_clinical, errors="coerce") == 1)
    for o in OUTCOMES:
        e, t = outcome_arrays(raw, o); ok = np.isfinite(t) & (t > 0)
        ev_all, ev_mr = int(e[ok].sum()), int(e[ok & mr_rec.to_numpy()].sum())
        res[o] = {"events_all": ev_all, "events_mre_with_record": ev_mr,
                  "epv_all": {k: ev_all / v for k, v in sets.items()},
                  "epv_mre_with_record": {k: ev_mr / v for k, v in sets.items()}}
        print(f"A26 {o}: events {ev_all}; EPV combined9 {ev_all / sets['combined9']:.1f}, "
              f"combined9+enriched {ev_all / sets['combined9_enriched']:.1f} ({sets['combined9_enriched']} candidates)", flush=True)
    save("A26", res)

# ------------------------------------------------------------------ A27 repeated exams, distinct operations
if "A27" in TODO:
    mt = pd.read_csv(f"{SYN}/data/v21_master_table.csv", usecols=["accession_number", "study_date"], dtype=str)
    mt["accession_number"] = norm(mt.accession_number)
    d = raw.copy()
    d["study_date"] = pd.to_datetime(d.accession_number.map(dict(zip(mt.accession_number, mt.study_date))), errors="coerce")
    per_pat = d.groupby(d.patient_id.astype(str)).size()
    res = {"exams": int(len(d)), "patients": int(per_pat.size), "patients_with_gt1_exam": int((per_pat > 1).sum()),
           "exams_from_patients_with_gt1": int(per_pat[per_pat > 1].sum()), "max_exams_per_patient": int(per_pat.max()),
           "undated_exams": int(d.study_date.isna().sum())}
    for o in OUTCOMES:
        e, t = outcome_arrays(d, o)
        ev = d[e & np.isfinite(t)].copy(); ev["t"] = t[e & np.isfinite(t)]
        ev["event_date"] = ev.study_date + pd.to_timedelta(ev.t * 365.25, unit="D")
        dated, undated = ev[ev.event_date.notna()], ev[ev.event_date.isna()]
        n_dated = 0
        for _, g in dated.groupby(dated.patient_id.astype(str)):
            dates = np.sort(g.event_date.values.astype("datetime64[D]").astype(int))
            n_dated += 1 + int((np.diff(dates) > 60).sum())
        pats_dated = set(dated.patient_id.astype(str))
        und_new_pat = undated[~undated.patient_id.astype(str).isin(pats_dated)]
        lower = n_dated + und_new_pat.patient_id.astype(str).nunique()
        upper = n_dated + len(undated)
        res[o] = {"exam_level_events": int(e.sum()), "patients_with_event": int(ev.patient_id.astype(str).nunique()),
                  "events_on_dated_exams": int(len(dated)), "distinct_on_dated": n_dated, "events_on_undated_exams": int(len(undated)),
                  "distinct_events_range": [lower, upper], "rule": "events of one patient within 60 days = one event"}
        print(f"A27 {o}: exam-level {int(e.sum())}, patients {res[o]['patients_with_event']}, distinct {lower}-{upper}", flush=True)
    res["imaging_dates"] = {"min": str(d.study_date.min().date()), "max": str(d.study_date.max().date()), "n_dated": int(d.study_date.notna().sum())}
    print(f"A27 patients >1 exam: {res['patients_with_gt1_exam']} of {res['patients']}; dates {res['imaging_dates']}", flush=True)
    save("A27", res)

# ------------------------------------------------------------------ A28 missingness
if "A28" in TODO:
    # the survival table is already imputed upstream (build_v21_dataset / v4: disease activity 0, SES 6, delay 0.318),
    # so missingness is read from the raw outcomes table of epiirn_v0.0.7.db (the DB the v3 outcomes were built from)
    import sqlite3
    raw_cols = [c for c in CLIN if c not in ("has_clinical", "sex") and not c.startswith("had_")]
    con = sqlite3.connect("file:/path/to/registry_db/OldDatabases/epiirn_v0.0.7.db?mode=ro", uri=True)
    o = pd.read_sql("SELECT accession_number, " + ", ".join(f'"{c}"' for c in raw_cols) + " FROM outcomes", con); con.close()
    o["accession_number"] = norm(o.accession_number); o = o.drop_duplicates("accession_number")
    m = raw[["accession_number", "modality", "has_clinical"]].merge(o, on="accession_number", how="left", validate="one_to_one")
    hc = pd.to_numeric(m.has_clinical, errors="coerce") == 1
    res = {"source": "outcomes table of epiirn_v0.0.7.db (raw, before imputation)", "share_missing": {}}
    for name, mk in (("all", np.ones(len(m), bool)), ("mre", (m.modality == "mr").to_numpy()),
                     ("mre_with_record", ((m.modality == "mr") & hc).to_numpy()), ("cte", (m.modality == "ct").to_numpy())):
        sub = m[mk]
        res["share_missing"][name] = {"n": int(mk.sum()), **{c: float(pd.to_numeric(sub[c], errors="coerce").isna().mean()) for c in raw_cols}}
    print("A28 MRE with record:", {k: round(v, 3) for k, v in res["share_missing"]["mre_with_record"].items() if k != "n"}, flush=True)
    print("A28 CTE:", {k: round(v, 3) for k, v in res["share_missing"]["cte"].items() if k != "n"}, flush=True)
    save("A28", res)
