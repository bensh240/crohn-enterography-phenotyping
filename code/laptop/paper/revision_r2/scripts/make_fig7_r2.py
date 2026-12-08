#!/usr/bin/env python3
"""R2 (9 Nov 2026): Fig. 7 with a fourth panel, the decision curve against the enriched clinical baseline .

Fig. 7c compares the combined model with the clinical-only and the enriched clinical models. The enriched baseline exists
only for MRE examinations with a linked clinical record (models refitted in that subgroup), so it gets its own panel d
instead of being overlaid on the all-examination curve of panel c. Panels a-c are drawn by the R1 code unchanged
(make_r1_figures.py, executed up to its figure loop, without the patient-level inputs that only Fig. 8 needs).
Values: nested_full_img_cpu_A10.json (decision curves, 5 years, fully nested predictions).
Output: revision_r2/out/figures/Fig7_validation.png
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
R1S = os.path.abspath(os.path.join(HERE, "..", "..", "revision_r1_writing", "scripts", "make_r1_figures.py"))
OUT = os.path.abspath(os.path.join(HERE, "..", "out", "figures"))
os.makedirs(OUT, exist_ok=True)

src = open(R1S).read()
src = src.split("\nfor fn in (figure2, figureS9")[0]
src = re.sub(r"\nPE = pd\.read_csv\([^\n]*\n", "\nPE = None\n", src)
src = re.sub(r"\nCASES = json\.load\([^\n]*\n", "\nCASES = {}\n", src)
assert "PE = None" in src and "CASES = {}" in src
g = {"__file__": R1S, "__name__": "r1figs"}
exec(compile(src, R1S, "exec"), g)
plt, A10 = g["plt"], g["A10"]

# draw a-c with the R1 function into a 2x2 grid: patch plt.subplots for that one call
orig = plt.subplots


def grid(*a, **k):
    fig, axes = orig(2, 2, figsize=(7.2, 5.9), gridspec_kw=dict(wspace=0.42, hspace=0.62))
    grid.axes = axes.ravel()
    return fig, grid.axes[:3]


plt.subplots = grid
saved = {}
real_savefig = plt.Figure.savefig


def keep(self, *a, **k):
    saved["fig"] = self


plt.Figure.savefig = keep
g["figure7"]()
plt.subplots, plt.Figure.savefig = orig, real_savefig
fig, ax = saved["fig"], grid.axes[3]

th = A10["thresholds"]; m = A10["surgery"]["mr_with_record"]
i20 = th.index(0.2)
assert [f"{m[k][i20]:.3f}" for k in ("clinical_enriched", "combined9_enriched")] == ["0.053", "0.076"]
G = g
G["panel_tag"](ax, "d", -0.10, 1.18)
ax.plot(th, m["combined9_enriched"], "-", color=G["GREEN"], lw=1.6, label="Enriched clinical + imaging")
ax.plot(th, m["clinical_enriched"], "-", color=G["BLUE"], lw=1.2, label="Enriched clinical")
ax.plot(th, m["treat_all"], "--", color=G["GREY"], lw=1.1, label="Treat all")
ax.axhline(0, color=G["RED"], lw=1.0, ls=":", label="Treat none")
ax.set_xlabel("Threshold probability", fontsize=7.2); ax.set_ylabel("Net benefit", fontsize=7.2)
ax.set_ylim(-0.05, max(m["combined9_enriched"]) * 1.25); ax.set_xlim(0, 0.5)
ax.legend(fontsize=5.6, frameon=False, loc="upper right")
ax.set_title("Decision curve, MRE with linked records", loc="left", fontsize=8); G["spines"](ax)
out = os.path.join(OUT, "Fig7_validation.png")
fig.savefig(out, bbox_inches="tight", facecolor="white", dpi=300)
print("WROTE", out)
