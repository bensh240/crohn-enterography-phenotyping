#!/usr/bin/env python3
"""15 Nov 2026: Fig. 2 and Supplementary Fig. S10 with the Stage-2 clinical variables of the primary (enriched) model.

Both schematics still said "13 clinical variables". Everything else is drawn by the R1 code unchanged
(make_r1_figures.py, executed up to its figure loop); the MRE input label of Fig. 2 keeps the 10 Nov wording ("T2 + T1").
Output: revision_r2/out/figures_2026_11_15/
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
R1S = os.path.abspath(os.path.join(HERE, "..", "..", "revision_r1_writing", "scripts", "make_r1_figures.py"))
OUT = os.path.abspath(os.path.join(HERE, "..", "out", "figures_2026_11_15"))
os.makedirs(OUT, exist_ok=True)
src = open(R1S).read().split("\nfor fn in (figure2, figureS9")[0]
src = re.sub(r"\nPE = pd\.read_csv\([^\n]*\n", "\nPE = None\n", src)
src = re.sub(r"\nCASES = json\.load\([^\n]*\n", "\nCASES = {}\n", src)
PATCH = [
    ('"MR enterography\\nnnU-Net bowel localization\\nT2 + post-contrast T1\\n16 coronal slices per sequence"',
     '"MR enterography\\nnnU-Net bowel localization\\nT2 + T1\\n16 coronal slices per sequence"'),
    ('"9 imaging\\nbiomarkers\\nshared by\\nMRE and CTE\\n+\\n13 clinical\\nvariables"',
     '"9 imaging\\nbiomarkers\\n(MRE and CTE)\\n+ 13 registry\\n+ 96 laboratory /\\nmedication\\nvariables"'),
    ('"finding probabilities (nine shared findings) + 13 clinical variables"',
     '"finding probabilities (nine shared findings) + clinical, laboratory and medication variables"'),    # 16 Nov: Supplementary Fig. S7 (old S9) labelled every T1 input "T1 + contrast"; the caption and the text say
    # T1-weighted, not consistently post-contrast. Same examination and slices, label only.
    ('("T1 + contrast", sorted(glob.glob(f"{src}/t1/slice_*.png")))', '("T1", sorted(glob.glob(f"{src}/t1/slice_*.png")))'),
]
for old, new in PATCH:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
src = src.replace('OUT = os.path.join(ROOT, "out", "figures_r1")', f'OUT = {OUT!r}')
assert f"OUT = {OUT!r}" in src
g = {"__file__": R1S, "__name__": "r1figs"}
exec(compile(src, R1S, "exec"), g)
g["figure2"]()
g["figureS10"]()
g["figureS9"]()            # -> FigS9_mre_input.png = Supplementary Fig. S7 in the 15 Nov numbering
print("WROTE", sorted(os.listdir(OUT)))
