#!/usr/bin/env python3
"""Reader study: per-finding agreement on the reads available so far (partial until all files are back).

Successor of reader_agreement_2026_11_17.py (same metrics), reading the reader files kept under
    <root>/reader_files/   (see reader_progress.py for the layout and the merge rules)

Three comparisons, per modality and finding:
  1. reader vs reader   : all pairs of reader files on the same examination; percent agreement, Cohen's kappa
  2. report vs reader   : report-derived training label vs each read; percent agreement, kappa   (needs --labels)
  3. model vs reader    : AUC from the probability; sensitivity, specificity, PPV, NPV, kappa from the call
                          (nested outer model of the case's fold, Youden threshold fixed before any read)

Rules
  * Unit: one read = one reader file x one examination. Each reader file counts as one reader.
  * Only codes 0 and 1 are analysed; 2 (not visible), 9 (resected), NA and blanks are left out for that finding.
  * DWI is not analysed on CTE.
  * Each read is its own reference: an examination read twice counts twice in comparisons 2 and 3.
  * Only the 171 examinations of the study are used.
  * A read whose modality (column B) was changed by the reader and no longer matches the study list is left out
    and printed, because the reader may have opened a different scan.

Inputs under <root>:
    Reader_study_model_predictions_2026-11-13.xlsx     probabilities (sheet Predictions)
    inputs/reader_calls.csv                            model calls at the pre-set thresholds
    --labels <csv>                                     optional: accession_number, modality, 10 label columns.
                                                       May cover one modality only; comparison 2 is then left
                                                       empty for the other. MRE and CTE training labels come from
                                                       different sources (MRE: all_preds of the old DB, on the
                                                       server; CTE: Phase9_V21/data/hsmp_bert_labels.csv).
Outputs: <root>/Reader_agreement_partial_<date>.csv (no case IDs) and <root>/inputs/reads_long_<date>.csv (case IDs).
"""
import argparse
import datetime
import glob
import itertools
import os
import re

import numpy as np
import openpyxl
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

import reader_progress as rp

FIND = [("Ileum inflammation", "ileum_inflammation"), ("Ileum wall enhancement", "ileum_wall_enhancement"),
        ("Ileum wall thickening", "ileum_wall_thickness"), ("Ileum restricted diffusion (DWI)", "ileum_dwi"),
        ("Ileum stenosis", "ileum_stenosis"), ("Ileum pre-stenotic dilatation", "ileum_pre_stenotic_dil"),
        ("Ileum comb sign", "ileum_comb_sign"), ("Ileum fistula", "ileum_fistula"),
        ("Ileum mesenteric edema or fat stranding", "ileum_mesenteric_edema"), ("Colon inflammation", "colon_inflammation")]
norm = lambda s: re.sub(r"\.0$", "", str(s).strip())


def collect_reads(rf, study, use_received=True, extra=None):
    """{(file, case): record} with, per reader file and case, the newest version in which the row is not empty.
    extra: an optional folder whose files are taken as the newest versions (e.g. reader_files/complete, which holds
    file 6 with its blank cells set to 0 by us on 26 Nov 2026)."""
    out = {}
    for k in rp.FILES:
        paths = [p for p in sorted(glob.glob(os.path.join(rf, "fw", "redistributed_2026-11-17", "*.xlsx")))
                 if rp.file_key(p) == k]
        if use_received:
            for d in sorted(glob.glob(os.path.join(rf, "received", "*"))):
                paths += [p for p in sorted(glob.glob(os.path.join(d, "*.xlsx")), key=os.path.getmtime)
                          if rp.file_key(p) == k]
        if extra:
            paths += [p for p in sorted(glob.glob(os.path.join(extra, "*.xlsx")), key=os.path.getmtime)
                      if rp.file_key(p) == k]
        for p in paths:
            for cid, rec in rp.load(p).items():
                if cid in study and rp.status(rec)[0] != "unread":
                    out[(k, cid)] = rec
    return out


def kap(x, y):
    return np.nan if len(set(x) | set(y)) < 2 else cohen_kappa_score(x, y)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.normpath(os.path.join(here, "..", "reader_study")))
    ap.add_argument("--labels", default=None)
    ap.add_argument("--no-received", action="store_true", help="use only the reads as of 17 Nov (check against the old run)")
    ap.add_argument("--date", default=datetime.date.today().isoformat())
    ap.add_argument("--out", default=None)
    ap.add_argument("--reader-split", type=int, default=None, metavar="SEED",
                    help="also write the reader 1 / reader 2 analysis (24 Nov 2026) with this seed to "
                         "<root>/Reader_agreement_reader1_reader2_<date>.csv")
    ap.add_argument("--na-as-zero", action="store_true",
                    help="code NA as 0 (absent), 26 Nov 2026; default leaves NA out like 2 and 9")
    ap.add_argument("--extra", default=None, help="folder of reader files read after received/ (newest versions)")
    a = ap.parse_args()

    pred = pd.read_excel(os.path.join(a.root, "Reader_study_model_predictions_2026-11-13.xlsx"), "Predictions",
                         dtype={"Case ID": str})
    pred["acc"] = pred["Case ID"].map(norm)
    pred = pred.set_index("acc")
    calls = pd.read_csv(os.path.join(a.root, "inputs", "reader_calls.csv"), dtype={"acc": str})
    calls["acc"] = calls.acc.map(norm)
    calls = calls.set_index("acc")
    assert len(pred) == 171 and set(pred.index) == set(calls.index)
    mod = pred.Modality.map(rp.modality)
    assert (calls.modality.map(rp.modality).loc[pred.index] == mod).all()
    lab = None
    if a.labels:
        lab = pd.read_csv(a.labels, dtype={"accession_number": str})
        lab["acc"] = lab.accession_number.map(norm)
        lab = lab.set_index("acc")
        assert set(lab.index) <= set(pred.index)          # may cover only part of the 171 (e.g. CTE only)
        assert (lab.modality.map(rp.modality) == mod.loc[lab.index]).all()

    reads = collect_reads(os.path.join(a.root, "reader_files"), set(pred.index), not a.no_received, a.extra)
    n_na0 = 0
    recs, other, mism, complete = [], {}, [], set()
    for (k, cid), rec in reads.items():
        m = mod[cid]
        if rec["mod"] != m:                 # the reader changed the modality: possibly a different scan was read
            mism.append((k, rec["row"], rec["mod"], m))
            continue
        if rp.status(rec)[0] == "complete":
            complete.add((k, cid))
        for j, (col, key) in enumerate(FIND):
            v = rec["f"][j]
            if v is None:
                continue
            if a.na_as_zero and v == "NA" and not (m == "CTE" and key == "ileum_dwi"):
                v = "0"; n_na0 += 1
            if v not in ("0", "1"):
                other[v] = other.get(v, 0) + 1
                continue
            if m == "CTE" and key == "ileum_dwi":
                continue
            recs.append(dict(acc=cid, reader=k, mod=m, finding=key, read=int(v),
                             report=int(float(lab.loc[cid, key])) if lab is not None and cid in lab.index else -1,
                             call=int(calls.loc[cid, "call_" + key]), prob=float(pred.loc[cid, col])))
    R = pd.DataFrame(recs)
    print("codes left out (not 0/1):", other, "| NA coded as 0:", n_na0 if a.na_as_zero else "no")
    print("reads left out, modality typed in the file differs from the study list (file, row, typed, study):", mism)
    print("valid cells:", len(R), "| examinations with a valid read:", R.groupby("mod").acc.nunique().to_dict(),
          "| reads (file x examination):", R[["mod", "acc", "reader"]].drop_duplicates().groupby("mod").size().to_dict())
    nread = R[["mod", "acc", "reader"]].drop_duplicates().groupby(["mod", "acc"]).size()
    print("examinations by number of reads:", {m: nread[m].value_counts().sort_index().to_dict() for m in ("MRE", "CTE")})

    rows = []
    for (m, k), d in R.groupby(["mod", "finding"], sort=False):
        pa, pb = [], []
        for _, g in d.groupby("acc"):
            for x, y in itertools.combinations(g.read.values, 2):
                pa.append(x); pb.append(y)
        pa, pb = np.array(pa), np.array(pb)
        y, rep, cal, p = d.read.values, d.report.values, d.call.values, d.prob.values
        tp, fp = ((cal == 1) & (y == 1)).sum(), ((cal == 1) & (y == 0)).sum()
        fn, tn = ((cal == 0) & (y == 1)).sum(), ((cal == 0) & (y == 0)).sum()
        sd = lambda u, v: u / v if v else np.nan
        row = dict(modality=m, finding=k, n_reads=len(d), n_exams=d.acc.nunique(), reader_pos=int(y.sum()),
                   ir_pairs=len(pa), ir_agree=np.mean(pa == pb) if len(pa) else np.nan,
                   ir_kappa=kap(pa, pb) if len(pa) else np.nan)
        has = rep >= 0
        if has.any():
            assert has.all()
            row.update(rep_agree=np.mean(rep == y), rep_kappa=kap(rep, y), report_pos=int(rep.sum()))
        else:
            row.update(rep_agree=np.nan, rep_kappa=np.nan, report_pos=np.nan)
        row.update(mod_auc=roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan, mod_agree=np.mean(cal == y),
                   mod_kappa=kap(cal, y), sens=sd(tp, tp + fn), spec=sd(tn, tn + fp), ppv=sd(tp, tp + fp),
                   npv=sd(tn, tn + fn), model_pos=int(cal.sum()))
        rows.append(row)
    T = pd.DataFrame(rows)
    order = [k for _, k in FIND]
    T["o"] = T.finding.map(order.index)
    T = T.sort_values(["modality", "o"], ascending=[False, True]).drop(columns="o")
    out = a.out or os.path.join(a.root, f"Reader_agreement_partial_{a.date}.csv")
    T.to_csv(out, index=False)
    if not a.out:
        R.to_csv(os.path.join(a.root, "inputs", f"reads_long_{a.date}.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(T.round(2).to_string(index=False))
    cols = ["ir_agree", "ir_kappa", "rep_agree", "rep_kappa", "mod_auc", "mod_agree", "mod_kappa", "sens", "spec", "ppv", "npv"]
    for m in ("MRE", "CTE"):
        print(m, "mean over findings:", T[T.modality == m][cols].mean().round(2).to_dict())
    print("saved:", out)

    # ---- model vs each reader separately (23 Nov 2026: no reconciliation of the reads; metrics per reader).
    # Each reader file is one reader, so an examination enters a reader's table once.
    rows = []
    for (rd, m, k), d in R.groupby(["reader", "mod", "finding"], sort=False):
        assert d.acc.is_unique
        y, rep, cal, p = d.read.values, d.report.values, d.call.values, d.prob.values
        tp, fp = ((cal == 1) & (y == 1)).sum(), ((cal == 1) & (y == 0)).sum()
        fn, tn = ((cal == 0) & (y == 1)).sum(), ((cal == 0) & (y == 0)).sum()
        sd = lambda u, v: u / v if v else np.nan
        row = dict(reader=rd, modality=m, finding=k, n_exams=len(d), reader_pos=int(y.sum()), model_pos=int(cal.sum()),
                   tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                   mod_auc=roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan, mod_agree=np.mean(cal == y),
                   mod_kappa=kap(cal, y), sens=sd(tp, tp + fn), spec=sd(tn, tn + fp), ppv=sd(tp, tp + fp),
                   npv=sd(tn, tn + fn))
        has = rep >= 0
        row.update(rep_agree=np.mean(rep == y) if has.all() else np.nan, rep_kappa=kap(rep, y) if has.all() else np.nan)
        rows.append(row)
    B = pd.DataFrame(rows)
    B["o"] = B.finding.map(order.index)
    B["r"] = B.reader.map(rp.FILES.index)
    B = B.sort_values(["modality", "r", "o"], ascending=[False, True, True]).drop(columns=["o", "r"])
    if not a.out:
        outb = os.path.join(a.root, f"Reader_agreement_by_reader_{a.date}.csv")
        B.to_csv(outb, index=False)
    nex = R[["reader", "mod", "acc"]].drop_duplicates().groupby(["reader", "mod"]).size()
    mcols = ["mod_auc", "sens", "spec", "ppv", "npv", "mod_kappa", "rep_agree", "rep_kappa"]
    summ = []
    for m in ("MRE", "CTE"):
        for rd in rp.FILES:
            t = B[(B.modality == m) & (B.reader == rd)]
            if t.empty:
                continue
            s = dict(modality=m, reader=rd, n_exams=int(nex.get((rd, m), 0)), findings_with_auc=int(t.mod_auc.notna().sum()))
            s.update(t[mcols].mean().round(2).to_dict())
            summ.append(s)
    print("\nModel vs each reader, mean over the findings (one reader = one file):")
    print(pd.DataFrame(summ).to_string(index=False))
    print("\nPer reader and finding (MRE):")
    print(B[B.modality == "MRE"].drop(columns=["tp", "fp", "fn", "tn", "rep_agree", "rep_kappa"]).round(2).to_string(index=False))
    if not a.out:
        print("saved:", outb)

    if a.reader_split is not None:
        reader_split(a, R, complete, pred, mod)


def model_metrics(y, cal, p):
    """Model vs one reference read per examination: same formulas as the per-reader table above."""
    tp, fp = ((cal == 1) & (y == 1)).sum(), ((cal == 1) & (y == 0)).sum()
    fn, tn = ((cal == 0) & (y == 1)).sum(), ((cal == 0) & (y == 0)).sum()
    sd = lambda u, v: u / v if v else np.nan
    return dict(n_exams=len(y), reader_pos=int(y.sum()), model_pos=int(cal.sum()),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                mod_auc=roc_auc_score(y, p) if p is not None and 0 < y.sum() < len(y) else np.nan,
                mod_agree=np.mean(cal == y),
                mod_kappa=kap(cal, y), sens=sd(tp, tp + fn), spec=sd(tn, tn + fp), ppv=sd(tp, tp + fp),
                npv=sd(tn, tn + fn))


def reader_split(a, R, complete, pred, mod):
    """Reference standard agreed on 24 Nov 2026: "reader 1" and "reader 2".

    No fixed pair of radiologists read the exams, so for each examination its complete reads (modality-mismatch reads
    already left out) are shuffled with a fixed seed: the first goes to reader 1, the second to reader 2
    (three reads: two are drawn the same way, the third is not used). An examination with one complete read so far
    gets that read in reader 1 or reader 2 at random. Each examination appears at most once in each table.
    The random stream of an examination depends only on the seed and on its row in the Predictions sheet, so the
    split of one examination does not change when reads of other examinations arrive.
    Reader 1 and reader 2 are each a mix of the five radiologists, not one person.
    Two populations: all (every examination with at least one complete read) and paired (two complete reads, so the
    two tables hold the same examinations). Partial reads are not used here.
    Reader 1 vs reader 2 (24 Nov 2026): paired examinations only, cells where
    both reads are 0/1; agreement and kappa, plus sens/spec/PPV/NPV of reader 2 with reader 1 as the reference so the
    numbers read like the model's (no AUC: reads are binary). Column `compared` says what is tested against `reference`.
    """
    order = [k for _, k in FIND]
    assign = []
    for i, cid in enumerate(pred.index):
        rd = sorted([k for (k, c) in complete if c == cid], key=rp.FILES.index)
        if not rd:
            continue
        rng = np.random.default_rng([a.reader_split, i])
        perm = [rd[j] for j in rng.permutation(len(rd))]
        if len(rd) >= 2:
            r1, r2 = perm[0], perm[1]
        else:
            r1, r2 = (perm[0], None) if rng.integers(2) == 0 else (None, perm[0])
        assign.append(dict(acc=cid, modality=mod[cid], n_complete_reads=len(rd), files_complete=";".join(rd),
                           reader1_file=r1, reader2_file=r2))
    A = pd.DataFrame(assign)
    # sanity checks
    assert A.acc.is_unique
    two = A[A.n_complete_reads >= 2]
    assert (two.reader1_file != two.reader2_file).all() and two.reader1_file.notna().all() and two.reader2_file.notna().all()
    one = A[A.n_complete_reads == 1]
    assert (one.reader1_file.isna() ^ one.reader2_file.isna()).all()
    print(f"\nReader 1 / reader 2 split, seed {a.reader_split}: examinations by number of complete reads (mismatch reads "
          "left out):", {m: A[A.modality == m].n_complete_reads.value_counts().sort_index().to_dict() for m in ("MRE", "CTE")})
    print("  examinations with no complete read:", int(len(pred) - len(A)))
    print("  one-read examinations put in reader 1 / reader 2:", int(one.reader1_file.notna().sum()), "/",
          int(one.reader2_file.notna().sum()))
    print("  files in reader 1:", A.reader1_file.value_counts().to_dict(), "| reader 2:", A.reader2_file.value_counts().to_dict())

    rows, summ = [], []
    for pop in ("all", "paired"):
        Ap = A if pop == "all" else two
        for slot in ("reader1", "reader2"):
            sel = Ap[["acc", slot + "_file"]].dropna()
            key = set(zip(sel[slot + "_file"], sel.acc))
            d0 = R[[(f, c) in key for f, c in zip(R.reader, R.acc)]]
            for m in ("MRE", "CTE"):
                nex = int((Ap.loc[Ap[slot + "_file"].notna(), "modality"] == m).sum())
                part = []
                for k in order:
                    d = d0[(d0["mod"] == m) & (d0.finding == k)]
                    if d.empty:
                        continue
                    assert d.acc.is_unique
                    row = dict(population=pop, reference=slot, compared="model", modality=m, finding=k)
                    row.update(model_metrics(d.read.values, d.call.values, d.prob.values))
                    part.append(row)
                rows += part
                t = pd.DataFrame(part)
                s = dict(population=pop, reference=slot, compared="model", modality=m, finding="MEAN over findings",
                         n_exams=nex,
                         findings_with_auc=int(t.mod_auc.notna().sum()))
                s.update(t[["mod_auc", "mod_agree", "mod_kappa", "sens", "spec", "ppv", "npv"]].mean().to_dict())
                summ.append(s)
    # reader 1 vs reader 2 on the paired examinations
    rsumm = []
    k1 = set(zip(two.reader1_file, two.acc)); k2 = set(zip(two.reader2_file, two.acc))
    d1 = R[[(f, c) in k1 for f, c in zip(R.reader, R.acc)]]
    d2 = R[[(f, c) in k2 for f, c in zip(R.reader, R.acc)]]
    P = d1.merge(d2, on=["acc", "mod", "finding"], suffixes=("_1", "_2"))
    assert (P.reader_1 != P.reader_2).all()
    for m in ("MRE", "CTE"):
        part = []
        for k in order:
            d = P[(P["mod"] == m) & (P.finding == k)]
            if d.empty:
                continue
            assert d.acc.is_unique
            row = dict(population="paired", reference="reader1", compared="reader2", modality=m, finding=k)
            row.update(model_metrics(d.read_1.values, d.read_2.values, None))
            part.append(row)
        rows += part
        t = pd.DataFrame(part)
        s = dict(population="paired", reference="reader1", compared="reader2", modality=m, finding="MEAN over findings",
                 n_exams=int((two.modality == m).sum()), findings_with_auc=0)
        s.update(t[["mod_agree", "mod_kappa", "sens", "spec", "ppv", "npv"]].mean().to_dict())
        rsumm.append(s)
    summ += rsumm
    T = pd.DataFrame(rows + summ)
    T["o"] = T.finding.map(lambda k: order.index(k) if k in order else len(order))
    T["p"] = T.population.map(["all", "paired"].index)
    T = T.sort_values(["p", "modality", "compared", "reference", "o"], ascending=[True, False, True, True, True]
                      ).drop(columns=["o", "p"])
    for c in ("n_exams", "findings_with_auc", "reader_pos", "model_pos", "tp", "fp", "fn", "tn"):
        T[c] = T[c].astype("Int64")
    T.insert(0, "seed", a.reader_split)
    T = T.rename(columns={"model_pos": "compared_pos", "mod_auc": "auc", "mod_agree": "agree", "mod_kappa": "kappa"})
    out = os.path.join(a.root, f"Reader_agreement_reader1_reader2_{a.date}.csv")
    T.to_csv(out, index=False)
    A.to_csv(os.path.join(a.root, "inputs", f"reader_split_{a.date}.csv"), index=False)   # case IDs: keep out of git
    S = pd.DataFrame(summ)
    print("\nModel vs reader 1 / reader 2, mean over findings (n_exams = examinations in the table for that modality):")
    print(S.round(2).to_string(index=False))
    print("saved:", out)
    print("reader_pos = positives of the reference read; compared_pos = positives of the model call or of reader 2")


if __name__ == "__main__":
    main()
