#!/usr/bin/env python3
"""R2 (12 Nov 2026): figures for the ENRICHED primary model (9 findings + 13 clinical + 96 laboratory / medication
variables), with the 13-variable clinical model kept as a secondary comparator (12 Nov).

Drawn by the R1 code (revision_r1_writing/scripts/make_r1_figures.py, executed up to its figure loop) with these changes:
  inputs   server_json/enriched_primary/labfix (same file names as R1) + fig_r1/; 13-variable values from the R1 server_json
  Fig. 5   a: primary rows = enriched model; two rows for the 13-variable comparator. c: laboratory / medication labels;
           hazard ratios (also S2) from the rerun without the examination with the erroneous calprotectin value
  Fig. 6   b: unified vs specialists from revx_S8_unified_vs_specialist.json (rerun with the enriched clinical block)
  Fig. 7   c, d: the 13-variable clinical curve added as a secondary comparator; d = MRE with linked records
  Fig. 8   risks of the five cases under the enriched model (header as make_fig8_r2.py)
  S2       118 predictors in two columns
Patient-level inputs are read from R1_SCRATCH (fig_r1/per_exam.csv, fig_r1/cases_fig8.json, assets/patients/), never committed.
Output: revision_r2/out/figures_enriched/
  R1_SCRATCH=<folder> python3 make_figs_enriched.py
"""
import json
import os
import shutil
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.abspath(os.path.join(HERE, ".."))
R1S = os.path.abspath(os.path.join(R2, "..", "revision_r1_writing", "scripts", "make_r1_figures.py"))
BASE = os.path.abspath(os.path.join(R2, "..", "revision_r1_writing", "server_json"))
ENR = os.path.join(R2, "server_json", "enriched_primary", "labfix")
OUT = os.path.join(R2, "out", "figures_enriched")
os.makedirs(OUT, exist_ok=True)
assert os.environ.get("R1_SCRATCH"), "set R1_SCRATCH to the folder with fig_r1/ and assets/patients/"

# composite input folder with the R1 file names
SJ = tempfile.mkdtemp(prefix="enr_sj_")
for f in os.listdir(ENR):
    if f.endswith(".json"):
        shutil.copy2(os.path.join(ENR, f), SJ)
for f in ("fig_r1_inputs.json", "fig_r1_extra.json"):
    shutil.copy2(os.path.join(ENR, "fig_r1", f), SJ)
# hazard ratios: the rerun without the one examination whose calprotectin value is a recording error (a23_excl_outlier.py);
# with it, the two calprotectin value columns have an inflated SD and a distorted per-SD hazard ratio
shutil.copy2(os.path.join(ENR, "excl_outlier", "revx_A23.json"), os.path.join(SJ, "revx_A23.json"))
B = lambda f: json.load(open(os.path.join(BASE, f)))
BNS, BA10 = B("nested_full_img_stage2.json"), B("nested_full_img_cpu_A10.json")
S8 = json.load(open(os.path.join(ENR, "revx_S8_unified_vs_specialist.json")))

LABN = {"ALBUMIN": "Albumin", "BASOPHILS": "Basophils", "CALPROTECTIN": "Calprotectin", "CRP": "CRP", "EOSINOPHILS": "Eosinophils",
        "ESR": "ESR", "HCT": "Haematocrit", "HEMOGLOBIN": "Haemoglobin", "LYMPHOCYTES": "Lymphocytes", "MCH": "MCH", "MCHC": "MCHC",
        "MCV": "MCV", "MONOCYTES": "Monocytes", "MPV": "MPV", "NEUTROPHILS": "Neutrophils", "PDW": "PDW", "PLT": "Platelets",
        "RBC": "Red cells", "RDW": "RDW", "WBC": "White cells"}
LSUM = {"median": "median", "max": "maximum", "n_high": "n flagged high", "n_tests": "n tests"}
MEDN = {"steroid_rx": "Corticosteroids", "asa": "5-ASA", "imm": "Immunomodulators", "advanced": "Advanced therapy"}
MSUM = {"ever_before": "ever", "active": "active at imaging", "n_courses_before": "n courses", "total_days_before": "total days"}

src = open(R1S).read().split("\nfor fn in (figure2, figureS9")[0]


def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:70], src.count(old))
    src = src.replace(old, new)


rep('SJ = os.path.join(ROOT, "server_json")', f"SJ = {SJ!r}")
rep('OUT = os.path.join(ROOT, "out", "figures_r1")', f"OUT = {OUT!r}")
# ---- labels for every predictor
rep('''        lab = PRETTY[k[5:]] if k.startswith("pred_") else CLIN_PRETTY.get(k[9:], k[9:])''', '''        lab = pretty(k)''')
rep('''    ax.set_yticklabels([PRETTY[f[5:]] if f.startswith("pred_") else CLIN_PRETTY.get(f[9:], f[9:]) for f in feats],
                       fontsize=6.4)''', '''    ax.set_yticklabels([pretty(f) for f in feats], fontsize=6.4)''')
# ---- Fig. 5a: enriched primary rows + the 13-variable comparator; taller panel c
rep('''    rows = [("Combined Cox", s["combined9"], RED), ("Imaging Cox", s["imaging9"], TEAL),
            ("Clinical Cox", s["clinical"], GREY), ("Enriched clinical", s["clinical_enriched"], BLUE),
            ("Enriched + imaging", s["combined9_enriched"], GREEN)]''',
    '''    rows = [("Combined Cox", s["combined9"], RED), ("Imaging Cox", s["imaging9"], TEAL),
            ("Clinical Cox", s["clinical"], GREY), ("Clinical, 13 variables", BNS["surgery"]["clinical"], BLUE),
            ("Imaging + clinical,\\n13 variables", BNS["surgery"]["combined9"], GREEN)]''')
rep('''    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.12], hspace=0.62, wspace=0.34, left=0.10, right=0.97,
                          top=0.93, bottom=0.09)''',
    '''    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 2.25], hspace=0.40, wspace=0.34, left=0.10, right=0.97,
                          top=0.95, bottom=0.06)''')
rep('''    ax.set_yticks(range(len(items))); ax.set_yticklabels([lab for lab, _ in items], fontsize=6.8)''',
    '''    ax.set_yticks(range(len(items))); ax.set_yticklabels([lab for lab, _ in items], fontsize=6.3)
    ax.set_ylim(-0.7, len(items) - 0.3)''')
rep('''Line2D([], [], color=BLUE, marker="s", ls="-", label="clinical variable")''',
    '''Line2D([], [], color=BLUE, marker="s", ls="-", label="clinical, laboratory or medication variable")''')
# ---- Fig. 6b: the rerun unified-versus-specialist comparison
rep('''    sp = D["stage2_unified_vs_specialist"]''',
    '''    sp = {o: {a: {"combined": {"pooled": S8[o][a]["pooled"], "fold_sd": S8[o][a]["fold_sd"]}} for a in ("unified", "specialist")} for o in OUTS}''')
rep('''"*submitted Stage-1 pipeline (not repeated in the revision)"''', '''"*Stage-1 models of the submitted version"''')
# ---- Fig. 7c: asserts for the enriched model + the 13-variable clinical curve
rep('''    assert f"{dc['combined9'][19]:.3f}" == "0.054" and f"{dc['clinical'][19]:.3f}" == "0.020"''',
    '''    assert f"{dc['combined9'][19]:.3f}" == "0.058" and f"{dc['clinical'][19]:.3f}" == "0.035"
    assert f"{BA10['surgery']['all']['clinical'][19]:.3f}" == "0.020"''')
rep('''    ax.plot(th, dc["clinical"], "-", color=BLUE, lw=1.2, label="Clinical only")
    ax.plot(th, dc["treat_all"], "--", color=GREY, lw=1.1, label="Treat all")
    ax.axhline(0, color=RED, lw=1.0, ls=":", label="Treat none")
    ax.set_xlabel("Threshold probability", fontsize=7.2); ax.set_ylabel("Net benefit", fontsize=7.2)
    ax.set_ylim(-0.05, max(dc["combined9"]) * 1.25); ax.set_xlim(0, 0.5)''',
    '''    ax.plot(th, dc["clinical"], "-", color=BLUE, lw=1.2, label="Clinical only")
    ax.plot(th, BA10["surgery"]["all"]["clinical"], "-.", color=BLUE, lw=0.9, alpha=.75, label="Clinical, 13 variables")
    ax.plot(th, dc["treat_all"], "--", color=GREY, lw=1.1, label="Treat all")
    ax.axhline(0, color=RED, lw=1.0, ls=":", label="Treat none")
    ax.set_xlabel("Threshold probability", fontsize=7.2); ax.set_ylabel("Net benefit", fontsize=7.2)
    ax.set_ylim(-0.05, max(dc["combined9"]) * 1.25); ax.set_xlim(0, 0.5)''')
# ---- Fig. 8 header (as make_fig8_r2.py)
rep("height_ratios=[0.22, 0.95, 0.83]", "height_ratios=[0.36, 0.95, 0.83]")
rep("""hax.text(0.01, 0.28, f"{s['tertile']} RISK""", """hax.text(0.01, 0.10, f"{s['tertile']} RISK""")
# ---- S2: 118 predictors in two columns
i0 = src.index('    terms = A23["hazard_ratios"]["combined9"]["surgery"]["terms"]')
i1 = src.index('    th = FI["config"]["thresholds"]\n    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6)')
src = src[:i0] + '''    terms = A23["hazard_ratios"]["combined9"]["surgery"]["terms"]
    feats = list(terms)
    M = np.array([[A23["hazard_ratios"]["combined9"][o]["terms"][f]["coef"] for o in OUTS] for f in feats])
    lim = np.abs(M).max()
    nimg = sum(1 for f in feats if f.startswith("pred_"))
    half = (len(feats) + 1) // 2
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 9.6), gridspec_kw=dict(wspace=1.15, left=0.22, right=0.93, top=0.95, bottom=0.07))
    for ax, sl in zip(axes, (slice(0, half), slice(half, len(feats)))):
        Ms, fs = M[sl], feats[sl]
        im = ax.imshow(Ms, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(3)); ax.set_xticklabels([OUTLABEL[o] for o in OUTS], fontsize=6.2, rotation=25, ha="right")
        ax.set_yticks(range(len(fs))); ax.set_yticklabels([pretty(f) for f in fs], fontsize=5.4)
        if sl.start == 0:
            ax.axhline(nimg - .5, color=INK, lw=1.2)
        for i in range(len(fs)):
            for j in range(3):
                ax.text(j, i, f"{np.exp(Ms[i, j]):.2f}", ha="center", va="center", fontsize=4.8,
                        color="white" if abs(Ms[i, j]) > lim * .55 else INK)
    fig.suptitle("Standardized Cox coefficients (cells: HR per 1 SD)", x=0.22, ha="left", fontsize=7.6, y=0.975)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03).ax.tick_params(labelsize=6)
    fig.savefig(f"{OUT}/FigS_feature_pathways.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

''' + src[i1:]

g = {"__file__": R1S, "__name__": "r1figs", "BNS": BNS, "BA10": BA10, "S8": S8}


def pretty(k):
    G = g
    if k.startswith("pred_"):
        return G["PRETTY"][k[5:]]
    if k.startswith("clinical_"):
        return G["CLIN_PRETTY"].get(k[9:], k[9:])
    if k.startswith("lab_"):
        name, summ = k[4:].split("_recent_4q_")
        return f"{LABN[name]}, {LSUM[summ]}"
    if k.startswith("med_"):
        for m in MEDN:
            if k.startswith(f"med_{m}_"):
                return f"{MEDN[m]}, {MSUM[k[len(m) + 5:]]}"
    raise KeyError(k)


g["pretty"] = pretty
exec(compile(src, R1S, "exec"), g)
plt, A10 = g["plt"], g["A10"]
for fn in ("figure5", "figure6", "figure8", "supplementary"):
    g[fn]()
    print("drew", fn)

# ---- Fig. 7 with panel d (as make_fig7_r2.py), MRE with linked records
orig = plt.subplots


def grid(*a, **k):
    fig, axes = orig(2, 2, figsize=(7.2, 5.9), gridspec_kw=dict(wspace=0.42, hspace=0.62))
    grid.axes = axes.ravel()
    return fig, grid.axes[:3]


plt.subplots = grid
saved = {}
real_savefig = plt.Figure.savefig
plt.Figure.savefig = lambda self, *a, **k: saved.__setitem__("fig", self)
g["figure7"]()
plt.subplots, plt.Figure.savefig = orig, real_savefig
fig, ax = saved["fig"], grid.axes[3]
th = A10["thresholds"]; m = A10["surgery"]["mr_with_record"]; mb = BA10["surgery"]["mr_with_record"]
i20 = th.index(0.2)
assert [f"{m[k][i20]:.3f}" for k in ("clinical", "combined9")] == ["0.053", "0.077"]
g["panel_tag"](ax, "d", -0.10, 1.18)
ax.plot(th, m["combined9"], "-", color=g["GREEN"], lw=1.6, label="Combined model")
ax.plot(th, m["clinical"], "-", color=g["BLUE"], lw=1.2, label="Clinical only")
ax.plot(th, mb["clinical"], "-.", color=g["BLUE"], lw=0.9, alpha=.75, label="Clinical, 13 variables")
ax.plot(th, m["treat_all"], "--", color=g["GREY"], lw=1.1, label="Treat all")
ax.axhline(0, color=g["RED"], lw=1.0, ls=":", label="Treat none")
ax.set_xlabel("Threshold probability", fontsize=7.2); ax.set_ylabel("Net benefit", fontsize=7.2)
ax.set_ylim(-0.05, max(m["combined9"]) * 1.25); ax.set_xlim(0, 0.5)
ax.legend(fontsize=5.6, frameon=False, loc="upper right")
ax.set_title("Decision curve, MRE with linked records", loc="left", fontsize=8); g["spines"](ax)
fig.savefig(os.path.join(OUT, "Fig7_validation.png"), bbox_inches="tight", facecolor="white", dpi=300)
print("WROTE", OUT, sorted(os.listdir(OUT)))
shutil.rmtree(SJ)
