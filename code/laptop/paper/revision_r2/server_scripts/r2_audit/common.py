"""r2_audit common paths + no-overwrite JSON writer. READ-ONLY on all inputs."""
import json
import os
import sqlite3

import pandas as pd

SYN = "/path/to/data/Phase9_V21"
OUT = f"{SYN}/revision_extra/r2_audit"
SPLIT = f"{SYN}/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv"
STAGE2 = f"{SYN}/clean_cd/v3_outcomes/phase2_survival_cd_from_master_v3.csv"   # = stage2_common.SURV_TABLE (v3, all)
CV5 = f"{SYN}/data_clean_cd_cv5/fold_0"                                        # train+val+test = all 7,170 with fold
DB = "/path/to/registry_db/epiirn_150626.db"
NNUNET_RAW = "/path/to/nnunet_finetune/raw/Dataset001_MRI"
NNUNET_SPLITS = "/path/to/nnunet_finetune/preprocessed/Dataset001_MRI/splits_final.json"


def ro(path=DB):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def pid(s):
    """patient id as a clean string (CSV tables store it as int or float)."""
    return pd.to_numeric(s, errors="coerce").astype("Int64").astype(str)


def write_json(name, obj):
    p = f"{OUT}/{name}"
    with open(p, "x") as f:          # 'x' = refuse to overwrite
        json.dump(obj, f, indent=1, default=str)
    print("WROTE", p)


def folds_all():
    f = pd.concat([pd.read_csv(f"{CV5}/{s}.csv", low_memory=False, usecols=["accession_number", "patient_id", "fold"])
                   for s in ("train", "val", "test")])
    f["accession_number"] = f.accession_number.astype(str)
    f["patient_id"] = pid(f.patient_id)
    assert f.accession_number.is_unique
    return f
