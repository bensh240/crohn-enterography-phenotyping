#!/usr/bin/env python3
"""R2 (10 Nov 2026): Fig. 1 with the revised cohort terminology.

Panel b no longer calls all 7,170 examinations a "clean Crohn's disease cohort": the box is the imaging-model training
resource, and the split box gives confirmed-CD and unclassified examinations per partition (4,412/437/482 and
1,482/186/171, as in the manuscript). Panel a says "T2 + T1" (T1 inputs are not uniformly post-contrast). Panels c and
d are unchanged (exclusions before prognosis and the corrected censoring are already shown).
Runs the paper generator of record (paper/npjdm/make_paper_figures.py, unchanged on disk) with the v3 numbers and only
figure1(); every patch must match exactly once.
Output: revision_r2/out/figures/Fig1_cohort.png
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
V3 = os.path.join(WT, "update_v3", "server_v3")
NPJ = "/path/to/private_repo/paper/npjdm"
OUT = os.path.abspath(os.path.join(HERE, "..", "out", "figures"))
CD, UN = (4412, 437, 482), (1482, 186, 171)
assert [a + b for a, b in zip(CD, UN)] == [5894, 623, 653] and sum(CD) == 5331 and sum(UN) == 1839
src = open(os.path.join(NPJ, "make_paper_figures.py")).read().split("for fn in (figure1, figure2")[0]
assert "Folded 2026-10-08" in src
P = [
    ("Clean Crohn's disease cohort\\n7,170 studies · 6,282 patients",
     "Imaging-model training resource\\n7,170 examinations · 6,282 patients"),
    ("Patient-level split\\ntrain 5,894 · validation 623 · test 653\\n0 patients span splits",
     "Patient-level split (CD + unclassified)\\ntrain 4,412 + 1,482 · validation 437 + 186\\n"
     "test 482 + 171 · 0 patients span splits"),
    ('"MR enterography\\nT2 + post-contrast T1", fc', '"MR enterography\\nT2 + T1", fc'),
]
for a, b in P:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
sys.argv = ["make_paper_figures.py", "--json", os.path.join(V3, "paper_numbers.json"), "--assets", HERE, "--out", OUT]
G = {"__file__": os.path.join(NPJ, "make_paper_figures.py"), "__name__": "paperfigs"}
exec(compile(src, "make_paper_figures.py", "exec"), G)
G["figure1"]()
print("wrote", os.path.join(OUT, "Fig1_cohort.png"))
