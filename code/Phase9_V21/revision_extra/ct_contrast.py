"""ct_contrast.py - E1 / R2.1 / R2.3: was the CTE series the model received acquired with intravenous contrast?

Population: every CT study of the imaging-model split (split table of 23.10, 1,457 studies; 1,447 in the prognosis
cohort). Series = the one the CT preprocessing used: the split table's main_series_path (pick_series on
epiirn_v0.0.6.db, 23.10), root from config.json folders[source] with source looked up for that relpath in the same DB
(one query, in memory; the per-accession query is slow on the network drive).
One DICOM header per series (first file, pydicom, no pixel data): ContrastBolusAgent (0018,0010),
ContrastBolusRoute (0018,1040), ContrastBolusVolume (0018,1041), ContrastBolusStartTime (0018,1042),
plus SeriesDescription, ProtocolName, StudyDescription, Manufacturer.
Classification (reported side by side, none is ground truth):
  header_agent  : ContrastBolusAgent present and not a "no contrast" value
  desc_contrast : SeriesDescription/ProtocolName/StudyDescription mention contrast or a contrast phase
  desc_noncon   : they say non-contrast / without
Summary overall, by vendor, split, and the prognosis cohort; the 30 most frequent agent strings for manual review.
READ-ONLY on the DICOM store. Writes $SYN/revision_extra/ct_contrast/{ct_contrast_per_study.csv, ct_contrast_summary.json}.

  python revision_extra/ct_contrast.py         (CPU, argus01/02)
"""
import json
import os
import re
import sqlite3
import sys

import pandas as pd
import pydicom

PH9 = "/path/to/code/Phase9_V21"
sys.path.insert(0, f"{PH9}/scripts")
import preprocess_ct as base  # noqa: E402

SYN = "/path/to/data/Phase9_V21"
SPLIT_TABLE = f"{SYN}/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv"
DB_CT = "/path/to/registry_db/OldDatabases/epiirn_v0.0.6.db"
OUT = f"{SYN}/revision_extra/ct_contrast"
NO_AGENT = re.compile(r"^\s*(none|no|n/?a|0|-|nil|without|no contrast)?\s*$", re.I)
KW_CON = re.compile(r"(\bC\+|\+C\b|CONTRAST|VENOUS|PORTAL|ARTER|ENHANC|\bIV\b|\bPV\b|POST.?CON|PHASE|OMNI|IOMERON|ULTRAVIST|VISIPAQUE|OPTIRAY)", re.I)
KW_NON = re.compile(r"(NON.?CON|W/?O\b|WITHOUT|PLAIN|NATIVE|\bPRE.?CON|\bNC\b)", re.I)


def tag(ds, name):
    v = ds.get(name, "")
    return "" if v is None else str(v).strip()


def main():
    global OUT
    OUT = os.environ.get("RX_OUT", OUT)            # test runs: scratch dir
    LIMIT = int(os.environ.get("RX_LIMIT", "0"))   # test runs: first N studies
    if os.path.exists(f"{OUT}/ct_contrast_summary.json"):
        sys.exit(f"REFUSE: {OUT}/ct_contrast_summary.json exists")
    t = pd.read_csv(SPLIT_TABLE, low_memory=False)
    ct = t[t.modality.astype(str).str.upper() == "CT"].copy()
    if LIMIT:
        ct = ct.head(LIMIT)
    folders = json.load(open(base.CONFIG_PATH))["folders"]
    conn = sqlite3.connect(f"file:{DB_CT}?mode=ro", uri=True)
    src_of = dict(conn.execute("SELECT relpath, source FROM dicoms WHERE Modality='CT' AND relpath IS NOT NULL").fetchall())
    conn.close()
    recs = []
    for _, r in ct.iterrows():
        acc = str(r.accession_number).strip()
        rec = {"accession_number": acc, "split": r.split, "vendor": r.vendor, "in_prognosis_cohort": bool(r.in_prognosis_cohort)}
        try:
            rel = str(r.main_series_path); src = src_of[rel]
            d = os.path.join(str(folders[str(src).lower().strip()]), rel)
            f = sorted(x for x in os.listdir(d) if not x.startswith("."))[0]
            ds = pydicom.dcmread(os.path.join(d, f), stop_before_pixels=True, force=True)
            for k in ("ContrastBolusAgent", "ContrastBolusRoute", "ContrastBolusVolume", "ContrastBolusStartTime",
                      "SeriesDescription", "ProtocolName", "StudyDescription", "Manufacturer"):
                rec[k] = tag(ds, k)
            desc = " | ".join([rec["SeriesDescription"], rec["ProtocolName"], rec["StudyDescription"]])
            rec["header_agent"] = not NO_AGENT.match(rec["ContrastBolusAgent"])
            rec["desc_contrast"] = bool(KW_CON.search(desc))
            rec["desc_noncon"] = bool(KW_NON.search(desc))
            rec["status"] = "ok"
        except Exception as e:
            rec["status"] = f"fail: {type(e).__name__}: {e}"
        recs.append(rec)
    df = pd.DataFrame(recs)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/ct_contrast_per_study.csv", index=False)
    okd = df[df.status == "ok"]

    def summ(x):
        return {"n": int(len(x)), "header_agent": int(x.header_agent.sum()), "desc_contrast": int(x.desc_contrast.sum()),
                "desc_noncon": int(x.desc_noncon.sum()), "agent_or_desc": int((x.header_agent | x.desc_contrast).sum()),
                "neither": int((~x.header_agent & ~x.desc_contrast).sum()),
                "route_iv": int(x.ContrastBolusRoute.str.upper().str.contains("IV|INTRAVEN", regex=True).sum())}
    res = {"population": "CT studies of the imaging-model split table (23.10)", "n_total": int(len(df)),
           "n_header_read": int(len(okd)), "failures": df.loc[df.status != "ok", ["accession_number", "status"]].to_dict("records"),
           "all": summ(okd), "prognosis_cohort": summ(okd[okd.in_prognosis_cohort]),
           "by_vendor": {v: summ(g) for v, g in okd.groupby("vendor")}, "by_split": {v: summ(g) for v, g in okd.groupby("split")},
           "top_agent_strings": okd.ContrastBolusAgent.value_counts().head(30).to_dict(),
           "top_series_descriptions_neither": okd[~okd.header_agent & ~okd.desc_contrast].SeriesDescription.value_counts().head(30).to_dict()}
    json.dump(res, open(f"{OUT}/ct_contrast_summary.json", "w"), indent=2)
    print(json.dumps({k: res[k] for k in ("n_total", "n_header_read", "all", "prognosis_cohort")}, indent=1))
    print("top agents:", res["top_agent_strings"])
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
