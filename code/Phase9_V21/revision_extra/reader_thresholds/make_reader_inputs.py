"""make_reader_inputs.py (16 Nov 2026): input CSVs for the reader-study threshold run. READ-ONLY on all data.

For each fully nested outer model k, writes <RT>/inputs/outer_<k>_reader.csv = the rows of
data_clean_cd_cv5/fold_<k>/test.csv for the reader-study cases scored by model k (used only to re-run inference and
check that the stored predictions are reproduced on the same hardware). Asserts that every reader case is in the
test split of exactly the fold the 13 Nov Excel names, and in no other fold's test split. Refuses to overwrite.

  python make_reader_inputs.py <reader_cases_171.csv> [<RT dir>]
"""
import os
import sys

import pandas as pd

SYN = "/path/to/data/Phase9_V21"
CV5 = f"{SYN}/data_clean_cd_cv5"
RT = sys.argv[2] if len(sys.argv) > 2 else f"{SYN}/revision_extra/reader_thresholds"
norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

R = pd.read_csv(sys.argv[1], dtype={"acc": str})
R["acc"] = norm(R.acc)
assert R.acc.is_unique and len(R) == 171, len(R)
assert R.modality.value_counts().to_dict() == {"MRE": 111, "CTE": 60}, R.modality.value_counts().to_dict()
os.makedirs(f"{RT}/inputs", exist_ok=True)
seen = {}
for k in range(5):
    te = pd.read_csv(f"{CV5}/fold_{k}/test.csv", low_memory=False)
    te["_acc"] = norm(te.accession_number)
    assert (te.fold == k).all()
    for a in set(R.acc) & set(te._acc):
        assert a not in seen, f"case in two test folds: {seen[a]} and {k}"
        seen[a] = k
    want = set(R.loc[R.outer_fold == k, "acc"])
    sub = te[te._acc.isin(want)]
    assert set(sub._acc) == want, f"fold {k}: {len(want - set(sub._acc))} reader cases missing from test.csv"
    mod = dict(zip(R.acc, R.modality.map({"MRE": "mr", "CTE": "ct"})))
    assert (sub.modality.str.lower() == sub._acc.map(mod)).all(), "modality mismatch"
    out = f"{RT}/inputs/outer_{k}_reader.csv"
    with open(out, "x") as f:
        sub.drop(columns="_acc").to_csv(f, index=False)
    print(f"fold {k}: {len(sub)} reader cases ({sub.modality.value_counts().to_dict()}) -> {out}")
assert len(seen) == 171 and all(seen[a] == f for a, f in zip(R.acc, R.outer_fold))
print("OK: all 171 reader cases are in the test split of the fold named in the Excel, and of no other fold")
