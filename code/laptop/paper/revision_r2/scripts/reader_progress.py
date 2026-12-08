#!/usr/bin/env python3
"""Reader study: progress tracker for the radiologists' annotation files.

Reads the reader files kept (outside git) under
    paper/revision_r2/reader_study/reader_files/
and reports, for the 171 examinations of the reader study, what has been read
and what is still missing.

Layout expected under --root (default: <repo>/paper/revision_r2/reader_study):
    Reader_study_model_predictions_2026-11-13.xlsx   sheet Predictions = the 171, sheet Removed = the 29 excluded
    reader_files/fw/redistributed_2026-11-17/*.xlsx  the lists each reader file should cover (reads as of 17 Nov)
    reader_files/received/<YYYY-MM-DD>/*.xlsx        files returned by the readers, one folder per date

Rules
  * A reader file is identified from its name: "template 3_1", "template 4", "template 5", "template 6", "template RCK".
  * The list a file should cover = its redistributed version, restricted to the 171.
  * Reads are matched by Case ID, never by row number (returned files may still use the old row order).
  * For each case the newest version of the file in which the row has any finding filled is used.
  * Complete read: MRE = all 10 finding cells filled; CTE = the 9 non-DWI cells filled (DWI is not assessed on CTE).
  * Partial = some of the required cells filled. Unread = none.
  * Unit: a "read" is one row (one reader file, one examination).

Outputs (written to <root>/reader_files/):
    READER_PROGRESS.md            counts only, no case IDs
    reader_progress_rows.csv      one line per reader file x case (case IDs: keep out of git)
    reader_progress_exams.csv     one line per examination of the 171 (case IDs: keep out of git)
"""
import argparse
import collections
import csv
import datetime
import glob
import os
import re

import openpyxl

FILES = ["3_1", "4", "5", "6", "RCK"]
FINDINGS = ["inflammation", "wall_enhancement", "wall_thickening", "dwi", "stenosis",
            "pre_stenotic_dilatation", "comb_sign", "fistula", "mesenteric_edema", "colon_inflammation"]
DWI = 3
VALID = {"0", "1", "2", "9", "NA"}


def norm(v):
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = str(v).strip().upper()
    return s or None


def modality(v):
    s = (norm(v) or "")
    return "CTE" if s.startswith("CT") else "MRE"


def file_key(path):
    m = re.search(r"template\s+(3_1|3_2|RCK|\d)", os.path.basename(path), re.I)
    return m.group(1).upper() if m else None


def load(path):
    ws = openpyxl.load_workbook(path, data_only=True)["Annotation"]
    rows = collections.OrderedDict()
    for i, r in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        if r[0] is None:
            continue
        cid = str(r[0]).strip()
        if cid.upper().startswith("EXAMPLE"):
            continue
        if cid in rows:
            raise SystemExit(f"duplicate case in {path} (row {i})")
        rows[cid] = dict(row=i, mod=modality(r[1]), reader=norm(r[2]), date=r[3],
                         f=[norm(v) for v in r[4:14]])
    return rows


def status(rec):
    need = [k for k in range(10) if not (rec["mod"] == "CTE" and k == DWI)]
    filled = [k for k in need if rec["f"][k] is not None]
    if not filled:
        return "unread", []
    if len(filled) == len(need):
        return "complete", []
    return "partial", [FINDINGS[k] for k in need if rec["f"][k] is None]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.normpath(os.path.join(here, "..", "reader_study")))
    a = ap.parse_args()
    rf = os.path.join(a.root, "reader_files")

    wb = openpyxl.load_workbook(os.path.join(a.root, "Reader_study_model_predictions_2026-11-13.xlsx"),
                                read_only=True, data_only=True)
    study = {str(r[0]).strip(): modality(r[1]) for r in list(wb["Predictions"].iter_rows(values_only=True))[1:] if r[0]}
    removed = {str(r[0]).strip() for r in list(wb["Removed"].iter_rows(values_only=True))[1:] if r[0]}
    assert len(study) == 171 and len(removed) == 29 and not (set(study) & removed)

    # versions of every reader file, oldest first
    versions = {k: [] for k in FILES}
    for p in sorted(glob.glob(os.path.join(rf, "fw", "redistributed_2026-11-17", "*.xlsx"))):
        versions[file_key(p)].append(("redistributed 2026-11-17", p))
    for d in sorted(glob.glob(os.path.join(rf, "received", "*"))):
        for p in sorted(glob.glob(os.path.join(d, "*.xlsx")), key=os.path.getmtime):
            k = file_key(p)
            if k not in versions:
                raise SystemExit(f"cannot tell which reader file this is: {p}")
            versions[k].append((f"received {os.path.basename(d)}", p))

    rows_out, per_file, notes = [], {}, []
    reads = collections.defaultdict(list)          # case -> [(file, status)]
    for k in FILES:
        loaded = [(label, load(p)) for label, p in versions[k]]
        base = loaded[0][1]
        assigned = [c for c in base if c in study]
        latest_label = loaded[-1][0]
        c = collections.Counter()
        seen = set()
        changed = 0
        for cid in assigned:
            rec, src = base[cid], loaded[0][0]
            for label, rows in loaded[1:]:
                if cid in rows and status(rows[cid])[0] != "unread":
                    if status(rec)[0] != "unread" and rec["f"] != rows[cid]["f"]:
                        changed += 1
                    rec, src = rows[cid], label
            st, miss = status(rec)
            bad = sorted({v for v in rec["f"] if v is not None and v not in VALID})
            c[st] += 1
            c[(st, rec["mod"])] += 1
            seen.add(cid)
            if st != "unread":
                reads[cid].append((k, st))
            rows_out.append(dict(file=k, case=cid, modality=rec["mod"], in_study="yes", status=st,
                                 missing_findings=";".join(miss), invalid_values=";".join(bad), source=src))
        # rows that are read but are not on this file's list: cases removed from the study
        # (kept in the files because they were already read) and, in returned files, study cases from an earlier list
        extra_study = extra_removed = 0
        for label, rows in loaded:
            for cid, rec in rows.items():
                if cid in seen:
                    continue
                st, miss = status(rec)
                if st == "unread":
                    continue
                seen.add(cid)
                if cid in study:
                    extra_study += 1
                    reads[cid].append((k, st))
                else:
                    extra_removed += 1
                rows_out.append(dict(file=k, case=cid, modality=rec["mod"],
                                     in_study="yes" if cid in study else "no (removed 13 Nov)", status=st,
                                     missing_findings=";".join(miss), invalid_values="", source=label + " (not on this file's list)"))
        last = loaded[-1][1]
        mod_mismatch = sum(1 for cid, r in last.items() if cid in study and r["mod"] != study[cid]
                           and status(r)[0] != "unread")
        not_in_returned = [cid for cid in assigned if cid not in last] if len(loaded) > 1 else []
        per_file[k] = dict(latest=latest_label, assigned=len(assigned), c=c, extra_study=extra_study,
                           extra_removed=extra_removed, changed=changed, not_in_returned=len(not_in_returned),
                           mod_mismatch=mod_mismatch,
                           no_reader_id=sum(1 for cid, r in last.items() if status(r)[0] != "unread" and not r["reader"]),
                           read_rows_latest=sum(1 for r in last.values() if status(r)[0] != "unread"))

    # per examination
    exams = []
    for cid, mod in study.items():
        comp = [f for f, st in reads[cid] if st == "complete"]
        part = [f for f, st in reads[cid] if st == "partial"]
        listed = sorted({r["file"] for r in rows_out if r["case"] == cid})
        exams.append(dict(case=cid, modality=mod, n_complete_reads=len(comp), files_complete=";".join(comp),
                          files_partial=";".join(part), files_listed=";".join(listed)))
    assert all(len(e["files_listed"].split(";")) >= 2 for e in exams)

    with open(os.path.join(rf, "reader_progress_rows.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
    with open(os.path.join(rf, "reader_progress_exams.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(exams[0].keys())); w.writeheader(); w.writerows(exams)

    L = []
    L.append("# Reader study: reading progress")
    L.append("")
    L.append(f"Generated {datetime.date.today().isoformat()} by `paper/revision_r2/scripts/reader_progress.py`. "
             "Counts only, no case IDs. Unit: a read = one row (one reader file, one examination).")
    L.append("")
    L.append("## Per reader file (cases of the 171 on the file's list)")
    L.append("")
    L.append("| File | Latest version | On the list | Complete | Partial | Unread | Left to read |")
    L.append("|---|---|---|---|---|---|---|")
    tot = collections.Counter()
    for k in FILES:
        p = per_file[k]; c = p["c"]
        left = c["partial"] + c["unread"]
        L.append(f"| {k} | {p['latest']} | {p['assigned']} | {c['complete']} | {c['partial']} | {c['unread']} | {left} |")
        tot.update(dict(assigned=p["assigned"], complete=c["complete"], partial=c["partial"], unread=c["unread"]))
    L.append(f"| **Total** | | **{tot['assigned']}** | **{tot['complete']}** | **{tot['partial']}** | **{tot['unread']}** | **{tot['partial'] + tot['unread']}** |")
    L.append("")
    L.append("Left to read, by modality (MRE / CTE): " + "; ".join(
        f"{k}: {per_file[k]['c'][('partial', 'MRE')] + per_file[k]['c'][('unread', 'MRE')]} / "
        f"{per_file[k]['c'][('partial', 'CTE')] + per_file[k]['c'][('unread', 'CTE')]}" for k in FILES))
    L.append("")
    L.append("## Per examination (the 171; each needs two complete reads)")
    L.append("")
    L.append("| Complete reads | All | MRE | CTE |")
    L.append("|---|---|---|---|")
    for n, label in ((2, "2 or more"), (1, "1"), (0, "0")):
        sel = [e for e in exams if (e["n_complete_reads"] >= 2 if n == 2 else e["n_complete_reads"] == n)]
        L.append(f"| {label} | {len(sel)} | {sum(e['modality'] == 'MRE' for e in sel)} | {sum(e['modality'] == 'CTE' for e in sel)} |")
    need = sum(max(0, 2 - e["n_complete_reads"]) for e in exams)
    L.append("")
    L.append(f"Reads still needed so that every examination has two complete reads: **{need}**. "
             "This is lower than the total left on the lists because 19 examinations are on three lists.")
    L.append("")
    L.append("## Notes per file")
    L.append("")
    for k in FILES:
        p = per_file[k]
        bits = []
        if p["latest"].startswith("redistributed"):
            bits.append("no file returned since 17 Nov; reads are as of 17 Nov")
        if p["not_in_returned"]:
            bits.append(f"{p['not_in_returned']} cases of the list are absent from the returned file (it uses the earlier list)")
        if p["extra_removed"]:
            bits.append(f"{p['extra_removed']} reads of cases removed from the study (not used)")
        if p["extra_study"]:
            bits.append(f"{p['extra_study']} reads of study cases that are not on this file's list (counted per examination)")
        if p["changed"]:
            bits.append(f"{p['changed']} earlier reads changed in the returned file")
        if p["mod_mismatch"]:
            bits.append(f"{p['mod_mismatch']} read rows where the modality typed in the file differs from the study list (to clarify)")
        if p["no_reader_id"]:
            bits.append(f"Reader ID empty in {p['no_reader_id']} of {p['read_rows_latest']} read rows")
        bad = sum(1 for r in rows_out if r["file"] == k and r["invalid_values"])
        if bad:
            bits.append(f"{bad} rows with a value outside 0/1/2/9/NA")
        L.append(f"- **{k}:** " + ("; ".join(bits) if bits else "nothing to note") + ".")
    L.append("")
    L.append("## Folder layout and how to update")
    L.append("")
    L.append("- `fw/`: the lists as first sent, with the reads returned up to 17 Nov 2026.")
    L.append("- `fw/redistributed_2026-11-17/`: the five lists after the redistribution of 17 Nov. These define what each reader file should cover.")
    L.append("- `received/<YYYY-MM-DD>/`: files returned by the readers, one folder per date. The file name must contain "
             "`template 3_1`, `template 4`, `template 5`, `template 6` or `template RCK`.")
    L.append("- To update: add the returned file to a new dated folder and rerun the script with "
             "`--root <main checkout>/paper/revision_r2/reader_study`. Reads are matched by case ID, not by row.")
    L.append("- The xlsx and csv files hold accession numbers and are ignored by git. Do not copy them into git or into messages.")
    L.append("")
    open(os.path.join(rf, "READER_PROGRESS.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
