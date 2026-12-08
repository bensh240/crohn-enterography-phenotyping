"""A1: the 20 internally annotated coronal T2 MRE cases of the nnU-Net fine-tune (Dataset001_MRI) mapped to the
imaging split, fully nested outer fold, centre and prognostic cohort. Counts only in the JSON. READ-ONLY."""
import glob
import json
import os

import pandas as pd

from common import NNUNET_RAW, NNUNET_SPLITS, SPLIT, STAGE2, folds_all, pid, write_json

cases = {}
for sub, role in (("imagesTr", "trval"), ("imagesTs", "test")):
    for p in sorted(glob.glob(f"{NNUNET_RAW}/{sub}/*_0000.nii.gz")):
        cases[os.path.basename(p)[:-len("_0000.nii.gz")]] = role
sp = json.load(open(NNUNET_SPLITS))[0]          # fold 0 = the shipped model (training log: 12 train / 4 val)
for c in sp["train"]:
    assert cases[c] == "trval"; cases[c] = "nnunet_train"
for c in sp["val"]:
    assert cases[c] == "trval"; cases[c] = "nnunet_val"
assert len(cases) == 20 and all(v != "trval" for v in cases.values())
nn = pd.DataFrame({"case_id": list(cases), "nnunet_role": list(cases.values())})
assert nn.case_id.str.match(r"^SRMM\d+$").all()
nn["accession_number"] = nn.case_id.str[1:]      # 'S' + Centre A accession

t = pd.read_csv(SPLIT, low_memory=False)
t["accession_number"] = t.accession_number.astype(str); t["patient_id"] = pid(t.patient_id)
f = folds_all()
s2 = pd.read_csv(STAGE2, low_memory=False, usecols=["accession_number", "patient_id", "fold", "split"])
s2["accession_number"] = s2.accession_number.astype(str); s2["patient_id"] = pid(s2.patient_id)

m = nn.merge(t[["accession_number", "patient_id", "split", "modality", "centre", "centre_code", "in_prognosis_cohort",
                "main_series_description"]], on="accession_number", how="left", validate="one_to_one")
m = m.merge(f[["accession_number", "fold"]], on="accession_number", how="left", validate="one_to_one")
m["exam_in_stage2"] = m.accession_number.isin(set(s2.accession_number))
m["patient_in_stage2"] = m.patient_id.isin(set(s2.patient_id))
found = m.split.notna()
pts = set(m.loc[found, "patient_id"])
# all imaging-split examinations of these patients (patient-level view)
allx = t[t.patient_id.isin(pts)].merge(f[["accession_number", "fold"]], on="accession_number", how="left")
# pre-flight on our own tables: one partition / one fold per patient
assert (t.groupby("patient_id").split.nunique() == 1).all()
assert (f.groupby("patient_id").fold.nunique() == 1).all()

vc = lambda s: {str(k): int(v) for k, v in s.value_counts(dropna=False).sort_index().items()}
res = {
    "source": {"nnunet_raw": NNUNET_RAW, "splits_final": NNUNET_SPLITS, "split_fold_used": 0,
               "id_rule": "case_id = 'S' + accession_number"},
    "n_cases": len(m), "nnunet_roles": vc(m.nnunet_role),
    "n_in_split_table": int(found.sum()), "n_unique_patients": len(pts),
    "modality": vc(m.modality), "centre": vc(m.centre), "centre_code": vc(m.centre_code),
    "main_series_description": vc(m.main_series_description),
    "imaging_partition": vc(m.split), "outer_fold": vc(m.fold),
    "partition_by_nnunet_role": {r: vc(g.split) for r, g in m.groupby("nnunet_role")},
    "fold_by_nnunet_role": {r: vc(g.fold) for r, g in m.groupby("nnunet_role")},
    "exam_in_prognosis_cohort_flag": vc(m.in_prognosis_cohort), "exam_in_stage2_table": int(m.exam_in_stage2.sum()),
    "patient_in_stage2_table": int(m[found].drop_duplicates("patient_id").patient_in_stage2.sum()),
    "any_case_in_test_partition": bool((m.split == "test").any()),
    "patients_all_exams": {"n_exams": int(len(allx)), "partition": vc(allx.split), "fold": vc(allx.fold),
                           "modality": vc(allx.modality),
                           "in_stage2": int(allx.accession_number.isin(set(s2.accession_number)).sum())},
}
print(json.dumps(res, indent=1))
write_json("a1_nnunet_cases.json", res)
