"""A8 (11 Nov 2026): does the report name the intravenous contrast agent? (R2.3: 'intravenous contrast agent').

Read-only. Population and report source as A47 (revision_extra/a47_protocol_from_data.py): the 7,170 examinations of
the Stage-1 table (groups.stage1_table), report text from the reports table of epiirn_v0.0.6.db (the text the labels
were extracted from; one report per accession, first row). Unit = examination. A mention is what the report says, not
proof of the protocol. Aggregates only, no identifiers.

  cd /path/to/data/Phase9_V21/revision_extra/r2_audit && python a8_iv_agent.py   (Argus01, crohn_vlm)
Writes a8_iv_agent.json next to this script (refuses to overwrite).
"""
import os
import sqlite3
import sys

import pandas as pd

sys.path.insert(0, "/path/to/code/Phase9_V21/heldout_full")
sys.path.insert(0, "/path/to/code/Phase9_V21/scripts")
from groups import norm, stage1_table  # noqa: E402
from common import OUT, write_json  # noqa: E402

if os.path.exists(f"{OUT}/a8_iv_agent.json"):
    sys.exit("REFUSE: a8_iv_agent.json exists")
DB6 = "/path/to/registry_db/OldDatabases/epiirn_v0.0.6.db"
CEN = {"Centre A": "A", "Centre B": "B", "Centre C": "C"}
P = {
    "gadolinium_any": r"גדולינ|gadol|dotarem|gadovist|clariscan|multihance|prohance|omniscan|דוטרם|גדוביסט",
    "mr_product": r"dotarem|gadovist|clariscan|multihance|prohance|omniscan|magnevist|primovist|דוטרם|גדוביסט|קלריסקן|מולטיהנס",
    "iodinated_any": r"omnipaque|iopamiro|ultravist|optiray|visipaque|xenetix|iomeron|אומניפק|יופמירו|אולטרוויסט|iodin|"
                     r"יוד(?:י|ית|יות|ים)?(?=[\s,.:;)]|$)",
    "ct_product": r"omnipaque|iopamiro|ultravist|optiray|visipaque|xenetix|iomeron|אומניפק|יופמירו|אולטרוויסט",
    "iv_dose_stated": r"(?:גדולינ\w*|gadol\w*|dotarem|gadovist|ח\"נ|חומר ניגוד|omnipaque|iopamiro|ultravist)"
                      r"[^\n.]{0,40}?\d+(?:\.\d+)?\s*(?:cc|ml|מ\"ל|מ״ל|סמ\"ק|mmol)",
}

s1 = stage1_table()
s1["c"] = s1.centre.map(CEN)
con = sqlite3.connect(f"file:{DB6}?mode=ro", uri=True)
r = pd.read_sql("SELECT accession_number, report FROM reports", con)
con.close()
r["acc"] = norm(r.accession_number)
r = r.dropna(subset=["report"]).drop_duplicates("acc")
m = s1.merge(r[["acc", "report"]], on="acc", how="left")
m["t"] = m.report.fillna("").str.lower()
res = {"definition": __doc__.split("\n\n")[1], "n": int(len(m)), "groups": {}}
for (c, mo), g in m.groupby(["c", "mod"]):
    res["groups"][f"{c}/{mo}"] = {"n": int(len(g)), "has_report": round(float(g.report.notna().mean()), 4),
                                  **{k: round(float(g.t.str.contains(p, regex=True).mean()), 4) for k, p in P.items()}}
assert res["n"] == 7170 and all(v["has_report"] == 1.0 for v in res["groups"].values())
print(res["groups"])
write_json("a8_iv_agent.json", res)
