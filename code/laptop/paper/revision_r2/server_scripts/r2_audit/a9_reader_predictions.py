"""a9 (13 Nov 2026): Stage-1 predictions for the reader-study cases, each from the fully nested outer model that was
trained WITHOUT that patient.

READ-ONLY. Input: accession numbers on stdin, one per line ("file,accession,modality" rows are accepted; only the
accession is used). Output: CSV on stdout (accession, modality, outer fold, the ten predicted probabilities) and a
summary on stderr. For every case it re-checks, against the actual train / early-stopping lists of that outer model,
that neither the examination nor any other examination of the same patient was used to fit it.
"""
import sys

import pandas as pd

SYN = "/path/to/data/Phase9_V21"
CV5 = f"{SYN}/data_clean_cd_cv5"
PRED = f"{SYN}/predictions/nested_full_img"
norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
want = []
for line in sys.stdin:
    p = [x.strip() for x in line.strip().split(",")]
    if p and p[0]:
        want.append(p[1] if len(p) >= 2 else p[0])
want = list(dict.fromkeys(want))
out = []
for k in range(5):
    sp = {s: pd.read_csv(f"{CV5}/fold_{k}/{s}.csv", low_memory=False, usecols=["accession_number", "patient_id"]) for s in ("train", "val", "test")}
    for s in sp:
        sp[s]["acc"] = norm(sp[s].accession_number); sp[s]["pid"] = norm(sp[s].patient_id)
    fit_acc = set(sp["train"].acc) | set(sp["val"].acc); fit_pid = set(sp["train"].pid) | set(sp["val"].pid)
    for m in ("mr", "ct"):
        d = pd.read_csv(f"{PRED}/outer_{k}/outer_{m}.csv", low_memory=False)
        d["acc"] = norm(d.accession_number)
        d = d[d.acc.isin(want)].merge(sp["test"][["acc", "pid"]], on="acc", how="left")
        assert d.pid.notna().all(), "prediction for a case outside the model's held-out fold"
        assert not d.acc.isin(fit_acc).any() and not d.pid.isin(fit_pid).any(), "case or patient in the model's training"
        d["outer_fold"] = k
        out.append(d)
r = pd.concat(out, ignore_index=True)
assert r.acc.is_unique
cols = [c for c in r.columns if c.startswith("pred_")]
assert len(cols) == 10, cols
assert ((r[cols] >= 0) & (r[cols] <= 1)).all().all(), "predictions are not probabilities"
r[["acc", "modality", "outer_fold"] + cols].to_csv(sys.stdout, index=False)
print(f"requested {len(want)} | with a nested out-of-fold prediction {len(r)} | not in the 7,170: {len(set(want) - set(r.acc))} | "
      f"by modality {r.modality.value_counts().to_dict()} | by fold {r.outer_fold.value_counts().sort_index().to_dict()}", file=sys.stderr)
