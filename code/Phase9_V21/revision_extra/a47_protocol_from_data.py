"""A47 (29 Oct 2026): protocol details that the data themselves can answer (R1.2, R1.3, R2.1, R2.3), before asking the
centres. Read-only on the DB, the report text and earlier per-exam outputs; no DICOM file is opened. Aggregates only.

Population: the 7,170 examinations of the Stage-1 table (groups.stage1_table; MRE 5,713, CTE 1,457), and the prognostic
cohort (stage2 = accessions in the v3 survival table).
1. Report technique (reports table of epiirn_v0.0.6.db, the report text the labels were extracted from; one report per
   accession, first row): share of examinations whose report mentions each item (Hebrew and English keyword rules below),
   by centre and modality. A mention is what the report says, not proof of the protocol.
2. MRE series (epiirn_150626.db dicoms, series level):
   - T2 used (AutoSegmentation/<acc>/<SeriesInstanceUID>.nii.gz, first file, as Phase6 crop_niftis.py): description
     classes and ScanOptions (fat suppression, breath-hold, respiratory triggering, single-shot).
   - T1 used (A46 per-exam CSV, uid = source series of the T1 input): description classes (post-contrast stated,
     subtraction, pre-contrast stated, DIXON fat or in-phase component, perianal/angled), one exclusive category per
     examination (first match in that order: subtraction, DIXON fat/in-phase, perianal, pre stated, post stated,
     unspecified), fat suppression and breath-hold. No timing: injection time is not in the DB, and series-time
     differences mix stations and DIXON components.
   - DWI: series whose description names a diffusion sequence (ADC/maps excluded); b-values parsed from the description
     (B50_400_800, B0-50-800, B800, B=0-400-800) and from Siemens SequenceName (*EP_B800T).
3. CTE: phase words in the series description of the series used (ct_contrast_per_study.csv), and how many headers
   recorded the bolus start time (too few for a delay estimate).
4. Report signatures: share of reports with a physician-title pattern in the last 300 characters (no names kept).

  python revision_extra/a47_protocol_from_data.py        (Argus01, crohn_vlm, CPU, < 5 min)
Writes clean_cd/v3_outcomes/revx_A47.json (no identifiers). Refuses to overwrite. RX_TEST_DIR=<dir> -> test output.
"""
import glob
import json
import os
import re
import sqlite3
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PH9 = "/path/to/code/Phase9_V21"
sys.path.insert(0, f"{PH9}/heldout_full"); sys.path.insert(0, f"{PH9}/scripts")
from groups import stage1_table, norm  # noqa: E402

SYN = "/path/to/data/Phase9_V21"
DB = "/path/to/registry_db/epiirn_150626.db"
DB6 = "/path/to/registry_db/OldDatabases/epiirn_v0.0.6.db"
AUTOSEG = "/path/to/mre_nifti/AutoSegmentation"
SURV = f"{SYN}/clean_cd/v3_outcomes/phase2_survival_cd_from_master_v3.csv"
A46 = f"{SYN}/revision_extra/t1_phase/a46_per_exam.csv"
CTC = f"{SYN}/revision_extra/ct_contrast/ct_contrast_per_study.csv"
OUTD = os.environ.get("RX_TEST_DIR", f"{SYN}/clean_cd/v3_outcomes")
OUT = f"{OUTD}/revx_A47.json"
CEN = {"Centre A": "A", "Centre B": "B", "Centre C": "C"}

# ---------------------------------------------------------------- 1. report technique keyword rules
# "שתי" alone also means "two" (e.g. "שתי הכליות"), so drinking is matched only as שתייה / שתיית / בשתייה.
REP = {
    "oral_any": r"שתיי|שתית|שתיה|בשתיה|פומי|אנטרלי|per os|\boral\b|\bper\b",
    "oral_neutral_clear": r"שקוף",
    "oral_lactulose": r"לבולק|levolac|לקטולוז|lactulose",
    "oral_hyperosmotic": r"היפראוסמוטי|hyperosmo",
    "oral_mannitol": r"מניטול|mannitol|manitol",
    "oral_peg": r"\bpeg\b|פוליאתילן|מקרוגול",
    "oral_volume_stated": r"\d+(\.\d+)?\s*(ליטר|liter|litre|l\b)|\d{3,4}\s*(מ\"ל|מ״ל|ml|cc|סמ\"ק|סמ״ק)\s*(מים|של שתי|לשתי|חומר ניגוד פומי)",
    "glucagon": r"גלוקגון|glucagon",
    "glucagon_im": r"(תוך שרירי|\bim\b)[^.]{0,40}גלוקגון|גלוקגון[^.]{0,20}\bim\b|glucagon[^.]{0,20}\bim\b",
    "buscopan": r"בוסקופן|בסקופן|buscopan|hyoscine",
    "iv_contrast": r"הזרקת|הזרקה|תוך ורידי|\biv\b|גדוליניום|gadol|contrast",
    "gadolinium": r"גדוליניום|gadol|dotarem|gadovist|clariscan|דוטרם|גדוביסט",
    "prone": r"בשכיבה על הבטן|\bprone\b",
    "dwi_mentioned": r"\bdwi\b|דיפוזיה|diffusion|dwibs",
    "fat_suppression": r"דיכוי שומן|חיסור שומן|דיכןי שומן|spair|\bfs\b|fat sat|fat.suppress|dixon",
    "dynamic_multiphase": r"דינמי|dynamic|מולטי.?פאזי|multi.?phas",
    "breath_hold": r"עצירת נשימה|breath.?hold|\bbh\b",
    "phase_portal_venous": r"פורטלי[ת]? |פאזה פורטלית|portal (venous )?phase|portovenous|פאזה ורידית|venous phase",
    "phase_enteric": r"אנטרית|פאזה אנטרלית|enteric phase|enterographic phase",
    "phase_arterial": r"פאזה עורקית|arterial phase|late arterial",
}
SIG = re.compile(r"(ד\"ר|ד״ר|דר'|Dr\.?\s|פרופ'|פרופסור|Prof\.?\s)")


def share(df, cols):
    return {c: round(float(df[c].mean()), 3) for c in cols}


def q(s):
    s = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
    return None if s.empty else {"n": int(len(s)), "median": round(float(s.median()), 1),
                                 "q1": round(float(s.quantile(.25)), 1), "q3": round(float(s.quantile(.75)), 1)}


def tsec(x):
    """DICOM TM (HHMMSS.frac) -> seconds."""
    try:
        s = str(x).strip()
        if not s or s.lower() == "nan":
            return np.nan
        s = s.split(".")[0].zfill(6)
        return int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:6]) + (float("0." + str(x).split(".")[1]) if "." in str(x) else 0.0)
    except Exception:
        return np.nan


def main():
    if os.path.exists(OUT):
        sys.exit(f"REFUSE: {OUT} exists")
    s1 = stage1_table()
    s1["c"] = s1.centre.map(CEN)
    surv = set(norm(pd.read_csv(SURV, usecols=["accession_number"], dtype=str).accession_number))
    s1["stage2"] = s1.acc.isin(surv)
    res = {"definition": __doc__.split("\n\n")[1:5], "population": {
        "stage1": {f"{c}/{mo}": int(n) for (c, mo), n in s1.groupby(["c", "mod"]).size().items()},
        "stage2": {f"{c}/{mo}": int(n) for (c, mo), n in s1[s1.stage2].groupby(["c", "mod"]).size().items()}}}

    # ------------------------------------------------------------ 1. reports
    con6 = sqlite3.connect(f"file:{DB6}?mode=ro", uri=True)
    r = pd.read_sql("SELECT accession_number, report FROM reports", con6)
    r["acc"] = norm(r.accession_number)
    r = r.dropna(subset=["report"]).drop_duplicates("acc")
    m = s1.merge(r[["acc", "report"]], on="acc", how="left")
    m["t"] = m.report.fillna("").str.lower()
    for k, p in REP.items():
        m[k] = m.t.str.contains(p, regex=True)
    m["signature_pattern"] = m.report.fillna("").str[-300:].str.contains(SIG)
    cols = list(REP) + ["signature_pattern"]
    res["reports"] = {"has_report": {f"{c}/{mo}": round(float(g.report.notna().mean()), 3) for (c, mo), g in m.groupby(["c", "mod"])}}
    for pop in ("stage1", "stage2"):
        D = m if pop == "stage1" else m[m.stage2]
        res["reports"][pop] = {f"{c}/{mo}": share(g, cols) for (c, mo), g in D.groupby(["c", "mod"])}

    # ------------------------------------------------------------ 2. MRE series
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    d = pd.read_sql("SELECT AccessionNumber, SeriesInstanceUID, SeriesDescription, SequenceName, ScanOptions, SeriesTime, "
                    "ImageOrientationPatient FROM dicoms WHERE Modality='MR'", con).drop_duplicates("SeriesInstanceUID")
    con.close()
    d["acc"] = norm(d.AccessionNumber)
    mr = s1[s1["mod"] == "mr"][["acc", "c", "stage2"]]
    d = d[d.acc.isin(set(mr.acc))].merge(mr, on="acc")
    d["D"] = d.SeriesDescription.fillna("").astype(str).str.upper()
    d["S"] = d.SequenceName.fillna("").astype(str).str.upper()
    d["O"] = d.ScanOptions.fillna("").astype(str).str.upper()
    d["t"] = d.SeriesTime.apply(tsec)
    by_uid = d.set_index("SeriesInstanceUID")

    def fatsat(x):
        return bool(re.search(r"\bFS\b|_FS|FS_|SPAIR|SPIR|FATSAT|DIXON.?W|_W$", x.D)) or bool(re.search(r"\bFS\b|SFS|SPAIR|SPIR|FSA|DIXW", x.O))

    def classes_t2(x):
        return {"fat_suppression": fatsat(x), "breath_hold": bool(re.search(r"\bBH\b|_BH|BH_|MBH|BREATH", x.D)),
                "resp_triggered": bool(re.search(r"TRIG|\bRT\b|_RT|NAV|PACE|RESP", x.D)),
                "single_shot": bool(re.search(r"HASTE|SSFSE|SSH|SS-?FSE|SSTSE", x.D))}

    POST = r"POST|\+C\b|\+CON|CONTR|\+GD|GD\b|GAD|_SUB|SUB$|SUBTR|DYN|DELAY|PV\b|PORTAL"

    def classes_t1(x):
        return {"post_stated": bool(re.search(POST, x.D)) and not bool(re.search(r"\bPRE\b|_PRE|PRE_|-CONTRAST", x.D)),
                "subtraction": bool(re.search(r"_SUB|SUB$|SUBTR|\bSUB\b", x.D)),
                "pre_stated": bool(re.search(r"\bPRE\b|_PRE|PRE_", x.D)),
                "dixon_fat_or_inphase": bool(re.search(r"DIXON", x.D)) and bool(re.search(r"_F$|\)_F|_F\b|_IN$|_IN\b|_OPP|_OP\b", x.D)),
                "perianal_angled": bool(re.search(r"ANUS|ANGLE|PERIAN|PELVI", x.D)),
                "fat_suppression": fatsat(x), "breath_hold": bool(re.search(r"\bBH\b|_BH|BH_|MBH|BREATH", x.D))}

    # T2 used
    t2 = []
    for row in mr.itertuples():
        fs = sorted(glob.glob(f"{AUTOSEG}/{row.acc}/*.nii.gz"))
        u = os.path.basename(fs[0])[: -len(".nii.gz")] if fs else None
        if u is not None and u in by_uid.index:
            x = by_uid.loc[u]
            t2.append({"c": row.c, "stage2": row.stage2, **classes_t2(x), "O": x.O})
    t2 = pd.DataFrame(t2)
    # T1 used
    a = pd.read_csv(A46, low_memory=False)
    a["acc"] = norm(a.accession)
    t1 = []
    for row in a.itertuples():
        if not isinstance(row.uid, str) or row.uid not in by_uid.index:
            continue
        x = by_uid.loc[row.uid]
        rec = {"c": row.centre, "D": x.D, **classes_t1(x)}
        rec["category"] = next((k for k in ("subtraction", "dixon_fat_or_inphase", "perianal_angled", "pre_stated",
                                            "post_stated") if rec[k]), "unspecified")
        t1.append(rec)
    t1 = pd.DataFrame(t1)
    # DWI
    dwi = d[d.D.str.contains(r"DWI|DIFF|EP2D_DIFF|DWIBS|RESOLVE") & ~d.D.str.contains(r"ADC|EADC|_FA\b|EXP")].copy()

    def bvals(x):
        b = set()
        for g in re.findall(r"B(\d{1,4}(?:[_\-,]\d{1,4})*)", x.D.replace("B=", "B")):
            b.update(int(v) for v in re.split(r"[_\-,]", g) if v.isdigit())
        b.update(int(v) for v in re.findall(r"EP_B(\d{1,4})", x.S))
        return sorted(v for v in b if v <= 3000)
    dwi["b"] = dwi.apply(bvals, axis=1)
    ex_b = dwi.groupby(["acc", "c"]).b.apply(lambda s: sorted(set(v for l in s for v in l))).reset_index()
    res["mre"] = {"t2_used": {}, "t1_used": {}, "dwi": {}}
    for c, g in t2.groupby("c"):
        res["mre"]["t2_used"][c] = {"n": int(len(g)), **share(g, ["fat_suppression", "breath_hold", "resp_triggered", "single_shot"]),
                                    "scan_options_top": g.O.value_counts().head(6).to_dict()}
    for c, g in t1.groupby("c"):
        res["mre"]["t1_used"][c] = {"n": int(len(g)), **share(g, ["post_stated", "subtraction", "pre_stated", "dixon_fat_or_inphase",
                                                                   "perianal_angled", "fat_suppression", "breath_hold"]),
                                    "category": g.category.value_counts().to_dict(),
                                    "unspecified_descriptions_top": g[g.category == "unspecified"].D.value_counts().head(8).to_dict(),
                                    "dixon_descriptions_top": g[g.dixon_fat_or_inphase].D.value_counts().head(8).to_dict()}
    nmr = mr.groupby("c").size()
    for c, g in ex_b.groupby("c"):
        withb = g[g.b.apply(len) > 0]
        res["mre"]["dwi"][c] = {"exams": int(nmr[c]), "exams_with_dwi_series": int(len(g)),
                                "exams_with_b_values_in_db": int(len(withb)),
                                "max_b": withb.b.apply(max).value_counts().head(6).to_dict(),
                                "b_sets": withb.b.apply(lambda l: "/".join(map(str, l))).value_counts().head(6).to_dict(),
                                "descriptions_top": dwi[dwi.c == c].D.value_counts().head(6).to_dict()}

    # ------------------------------------------------------------ 3. CTE
    ct = pd.read_csv(CTC, low_memory=False)
    ct["D"] = (ct.SeriesDescription.fillna("") + " | " + ct.ProtocolName.fillna("")).str.upper()
    ct["bolus_s"] = ct.ContrastBolusStartTime.apply(tsec)
    res["cte"] = {"n": int(len(ct)), "bolus_start_in_header": int(ct.bolus_s.notna().sum()),
                  "phase_word_in_description": {k: int(ct.D.str.contains(p).sum()) for k, p in
                                                {"portal_venous": r"VENOUS|PORTAL|\bPV\b", "arterial": r"\bART|ARTER",
                                                 "enteric_phase": r"ENTERIC", "delayed": r"DELAY",
                                                 "enterography_protocol_name": r"ENTEROG"}.items()},
                  "description_top": ct.SeriesDescription.fillna("").str.upper().value_counts().head(8).to_dict()}
    os.makedirs(OUTD, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str)[:20000])
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
