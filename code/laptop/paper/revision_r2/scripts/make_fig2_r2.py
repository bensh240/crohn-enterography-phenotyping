#!/usr/bin/env python3
"""R2 (10 Nov 2026): Fig. 2 with the MRE input labelled "T2 + T1" instead of "T2 + post-contrast T1".

The selected T1 inputs were not consistently post-contrast at centres B and C (E1, R1.2, R2.1; Supplementary Methods SM5
and Table S28), so the schematic should not call every MRE T1 input post-contrast. Everything else is drawn by the R1
code unchanged (make_r1_figures.py, executed up to its figure loop without the patient-level inputs that only Fig. 8
needs); exactly one string is patched.
Output: revision_r2/out/figures/Fig2_pipeline.png
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
R1S = os.path.abspath(os.path.join(HERE, "..", "..", "revision_r1_writing", "scripts", "make_r1_figures.py"))
OUT = os.path.abspath(os.path.join(HERE, "..", "out", "figures"))
os.makedirs(OUT, exist_ok=True)
src = open(R1S).read().split("\nfor fn in (figure2, figureS9")[0]
src = re.sub(r"\nPE = pd\.read_csv\([^\n]*\n", "\nPE = None\n", src)
src = re.sub(r"\nCASES = json\.load\([^\n]*\n", "\nCASES = {}\n", src)
old = '"MR enterography\\nnnU-Net bowel localization\\nT2 + post-contrast T1\\n16 coronal slices per sequence"'
assert src.count(old) == 1
src = src.replace(old, '"MR enterography\\nnnU-Net bowel localization\\nT2 + T1\\n16 coronal slices per sequence"')
src = src.replace('OUT = os.path.join(ROOT, "out", "figures_r1")', f'OUT = {OUT!r}')
assert f"OUT = {OUT!r}" in src
g = {"__file__": R1S, "__name__": "r1figs"}
exec(compile(src, R1S, "exec"), g)
g["figure2"]()
print("WROTE", os.path.join(OUT, "Fig2_pipeline.png"))
