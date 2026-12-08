#!/usr/bin/env python3
"""R2 (11 Nov 2026): Fig. 8 with the panel titles no longer covered by the risk badge.

Everything is drawn by the R1 code unchanged (make_r1_figures.py, executed up to its figure loop); only the header row
of each case is made taller and the badge moved below the title. Inputs (read-only copies from the server, not in git
because they hold patient images): R1_SCRATCH/fig_r1/{per_exam.csv, cases_fig8.json} from
/path/to/data/Phase9_V21/clean_cd/v3_outcomes/fig_r1/, and R1_SCRATCH/assets/patients/<accession>/
slice*07-10*.png from the image_dir of the split table (the five cases of the figure; R1 used these four slices,
so the figure shows slice 09, as before). Checked 11 Nov: the five case images are pixel-identical to the R1 figure.
Output: revision_r2/out/figures/Fig8_patients.png
  R1_SCRATCH=<folder> python3 make_fig8_r2.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
R1S = os.path.abspath(os.path.join(HERE, "..", "..", "revision_r1_writing", "scripts", "make_r1_figures.py"))
OUT = os.path.abspath(os.path.join(HERE, "..", "out", "figures"))
assert os.environ.get("R1_SCRATCH"), "set R1_SCRATCH to the folder with fig_r1/ and assets/patients/"
src = open(R1S).read().split("\nfor fn in (figure2, figureS9")[0]
old_h = "height_ratios=[0.22, 0.95, 0.83]"
old_b = "hax.text(0.01, 0.28, f\"{s['tertile']} RISK"
assert src.count(old_h) == 1 and src.count(old_b) == 1
src = src.replace(old_h, "height_ratios=[0.36, 0.95, 0.83]")
src = src.replace(old_b, "hax.text(0.01, 0.10, f\"{s['tertile']} RISK")
src = src.replace('OUT = os.path.join(ROOT, "out", "figures_r1")', f'OUT = {OUT!r}')
assert f"OUT = {OUT!r}" in src
g = {"__file__": R1S, "__name__": "r1figs"}
exec(compile(src, R1S, "exec"), g)
g["figure8"]()
print("WROTE", os.path.join(OUT, "Fig8_patients.png"))
