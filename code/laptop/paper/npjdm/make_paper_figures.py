#!/usr/bin/env python3
"""Main and supplementary figures for the npj Digital Medicine manuscript.

    python make_paper_figures.py --json paper_numbers.json --assets <thesis_assets> --out <figdir>

Every number is read from paper_numbers.json or from the locked clean-CD tables; nothing is
hard-coded except cohort counts that are fixed by the dataset definition.

Folded 2026-10-08 (update_v3/scripts/fold_paper_figs.py): the round-3 changes after the outcome-label fix (Fig 1c/d real
censoring, Fig 2 TabFM box, Fig 5a x-limit, Fig 8 five cases incl. ID_REDACTED_06) and round 4 (Fig 1 b,c by stage).
The figures of record are made with the v3 numbers and the v3 overlay assets built by update_v3/scripts/paper_figs_v3.py:
    python make_paper_figures.py --json <repo>/update_v3/server_v3/paper_numbers.json --assets <overlay> --out <figdir>
paper_numbers.json in this directory is the v1 (published) file. Pre-fold copy: backup_20261008_before_v3_fold/.
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

INK, MUTED, LIGHT = "#1A2733", "#7A8794", "#D8DEE4"
TEAL, BLUE, AMBER, RED, GREEN, GREY = "#0E7C7B", "#3B6EA8", "#E0A030", "#B4453C", "#2E7D5B", "#9AA5B1"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#B9C2CB",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.titlesize": 9, "axes.titleweight": "bold", "figure.dpi": 300, "savefig.dpi": 300,
})

LABELS = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi",
          "ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_comb_sign", "ileum_fistula",
          "colon_inflammation", "ileum_mesenteric_edema"]
PRETTY = {"ileum_inflammation": "Ileal inflammation", "ileum_wall_enhancement": "Wall enhancement",
          "ileum_wall_thickness": "Wall thickening", "ileum_dwi": "Restricted diffusion",
          "ileum_stenosis": "Stenosis", "ileum_pre_stenotic_dil": "Pre-stenotic dilatation",
          "ileum_comb_sign": "Comb sign", "ileum_fistula": "Fistula",
          "colon_inflammation": "Colonic inflammation", "ileum_mesenteric_edema": "Mesenteric edema"}
INFLAM = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi",
          "ileum_comb_sign", "colon_inflammation", "ileum_mesenteric_edema"]
DAMAGE = ["ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_fistula"]
OUTLABEL = {"surgery": "Surgery", "steroid": "Steroid dependence", "biologic": "Biologic switch"}
CLIN_PRETTY = {
    "Time_to_index": "Time from diagnosis to imaging", "age_at_diagnosis": "Age at diagnosis",
    "CCI_at_diagnosis": "Charlson comorbidity index", "disease_activity_5": "Disease-activity cluster",
    "SES_points": "Socioeconomic status", "diagnostic_delay": "Diagnostic delay",
    "had_surgery_before": "Prior surgery", "had_steroid_dep_before": "Prior steroid dependence",
    "had_biologic_switch_before": "Prior biologic switch", "had_EIM_before": "Prior extraintestinal manifestation",
    "had_perianal_before": "Prior perianal disease", "sex": "Sex",
    "has_clinical": "Clinical record available"}


def nice(v):
    return CLIN_PRETTY.get(v["label"], v["label"])

ap = argparse.ArgumentParser()
ap.add_argument("--json", required=True)
ap.add_argument("--assets", required=True)
ap.add_argument("--out", required=True)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
D = json.load(open(A.json))


def panel_tag(ax, s, dx=-0.12, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")


def box(ax, x, y, w, h, text, fc="white", ec="#8A95A1", fs=7.2, weight="normal", tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.3, zorder=2, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, zorder=3, weight=weight, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, c=GREY, lw=1.1):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 color=c, lw=lw, zorder=1, shrinkA=1, shrinkB=1))


def clean(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")


# ------------------------------------------------------------------ FIGURE 1
def figure1():
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(2, 2, hspace=0.22, wspace=0.16, left=0.04, right=0.98, top=0.94, bottom=0.04)

    # (a) data-source architecture
    ax = fig.add_subplot(gs[0, 0]); clean(ax); panel_tag(ax, "a", -0.02, 1.06)
    ax.set_title("Nationwide data infrastructure", loc="left", x=0.05)
    box(ax, .10, .855, .80, .10, "epi-IIRN nationwide IBD cohort\n74,372 patients with IBD",
        fc="#EAF3F3", ec=TEAL, fs=7.4, weight="bold")
    box(ax, .10, .735, .80, .075, "4 Israeli HMOs  ·  ~98% population coverage", fc="white", ec=TEAL, fs=6.8)
    src = ["demographics\n& diagnoses", "medication\npurchases", "laboratory\nresults",
           "procedures &\nhospital data"]
    for i, s in enumerate(src):
        box(ax, .035 + i * .238, .565, .21, .105, s, fs=6.3)
        arrow(ax, .5, .735, .14 + i * .238, .672)
    box(ax, .04, .40, .92, .085, "deterministic linkage by national identification number",
        fc="#FBF3E3", ec=AMBER, fs=6.8)
    arrow(ax, .5, .565, .5, .487)
    box(ax, .10, .255, .80, .085, "enterography from participating imaging centres\nCentre A  ·  Centre B  ·  Centre C",
        fc="white", ec=BLUE, fs=7)
    arrow(ax, .5, .40, .5, .342)
    box(ax, .10, .075, .38, .135, "MR enterography\nT2 + post-contrast T1", fc="#EDF2F8", ec=BLUE, fs=6.8)
    box(ax, .53, .075, .38, .135, "CT enterography\nbowel-localized", fc="#EDF2F8", ec=BLUE, fs=6.8)
    arrow(ax, .42, .255, .29, .215); arrow(ax, .58, .255, .72, .215)

    # (b) detection cohort (Stage 1)
    ax = fig.add_subplot(gs[0, 1]); clean(ax); panel_tag(ax, "b", -0.02, 1.06)
    ax.set_title("Detection cohort (Stage 1)", loc="left", x=0.05)
    box(ax, .02, .825, .68, .14, "Full imaging asset\n8,053 enterography studies", fs=7.4, weight="bold")
    arrow(ax, .35, .822, .35, .778)
    box(ax, .73, .63, .27, .15, "excluded\n883 UC studies\n(510 MR, 373 CT)", fc="#FAEDEC", ec=RED, fs=6.2)
    arrow(ax, .70, .705, .73, .705, c=RED)
    box(ax, .02, .635, .68, .14, "Clean Crohn's disease cohort\n7,170 studies · 6,282 patients",
        fc="#EAF3F3", ec=TEAL, fs=7.4, weight="bold")
    arrow(ax, .35, .632, .35, .588)
    box(ax, .02, .42, .68, .165,
        "5,331 registry-confirmed CD\n+ 1,839 without registry subtype (flagged)\nMR 5,713 (79.7%) · CT 1,457 (20.3%)", fs=6.8)
    arrow(ax, .35, .417, .35, .373)
    box(ax, .02, .225, .68, .145, "Patient-level split\ntrain 5,894 · validation 623 · test 653\n0 patients span splits",
        fc="white", ec=BLUE, fs=6.9)
    arrow(ax, .35, .222, .35, .178)
    box(ax, .02, .02, .68, .155, "Performance reported on\nthe CD test studies\n482 (312 MR · 170 CT)",
        fc="#EDF2F8", ec=BLUE, fs=6.9, weight="bold")

    # (c) stage-2 cohort
    ax = fig.add_subplot(gs[1, 0]); clean(ax); panel_tag(ax, "c", -0.02, 1.06)
    ax.set_title("Prediction cohort (Stage 2)", loc="left", x=0.05)
    t1 = D["table1"]["survival_cohort"]
    npat = t1["overall"]["n_patients"]
    box(ax, .06, .835, .88, .145,
        "Excluded before prediction\n2,022 of the 7,170 studies (1,845 patients)\n"
        "1,839 without registry subtype · 183 CD without linked outcomes", fc="#FAEDEC", ec=RED, fs=6.0)
    arrow(ax, .5, .833, .5, .80)
    box(ax, .10, .68, .80, .118,
        f"CD studies with linked epi-IIRN outcomes\n{t1['overall']['n_studies']:,} studies · {npat:,} patients",
        fc="#EAF3F3", ec=TEAL, fs=7.4, weight="bold")
    box(ax, .10, .535, .37, .09, f"MR enterography\n{t1['MRE']['n_studies']:,} studies", fs=7)
    box(ax, .53, .535, .37, .09, f"CT enterography\n{t1['CTE']['n_studies']:,} studies", fs=7)
    arrow(ax, .40, .68, .29, .627); arrow(ax, .60, .68, .71, .627)
    outs = [("surgery", RED), ("steroid", AMBER), ("biologic", BLUE)]
    for i, (o, c) in enumerate(outs):
        ev = t1["overall"][f"events_{o}"]
        box(ax, .06, .395 - i * .125, .88, .1,
            f"{OUTLABEL[o]}   {ev['n']:,} events  ({ev['pct']:.1f}%)", fc="white", ec=c, fs=7.2)
    ax.text(.5, .035, f"time zero = imaging date · median follow-up {t1['overall']['followup_surgery_years']['median']:.1f} y",
            ha="center", fontsize=6.6, color=MUTED)

    # (d) timeline
    ax = fig.add_subplot(gs[1, 1]); clean(ax); panel_tag(ax, "d", -0.02, 1.06)
    ax.set_title("Analysis timeline for one patient", loc="left", x=0.05)
    ax.plot([.08, .94], [.52, .52], color=LIGHT, lw=3, solid_capstyle="round")
    marks = [(.12, "Diagnosis", MUTED), (.40, "Index enterography\n(time zero)", TEAL),
             (.94, "Censoring: June 2024,\ndeath or 10 y", MUTED)]
    for x, lab, c in marks:
        ax.plot([x], [.52], "o", ms=7, color=c, zorder=3)
        ax.text(x, .60, lab, ha="center", va="bottom", fontsize=7.4, color=c,
                weight="bold" if c == TEAL else "normal")
    tti = t1["MRE"]["time_dx_to_imaging_years"]
    if tti:
        ax.annotate("", xy=(.40, .40), xytext=(.12, .40),
                    arrowprops=dict(arrowstyle="<->", color=MUTED, lw=.9))
        ax.text(.26, .335, f"median {tti['median']:.1f} y", ha="center", fontsize=7.0, color=MUTED)
    ax.annotate("", xy=(.94, .40), xytext=(.40, .40),
                arrowprops=dict(arrowstyle="<->", color=TEAL, lw=.9))
    ax.text(.67, .335, "follow-up to first event or censoring", ha="center", fontsize=7.0, color=TEAL)
    ax.text(.5, .19, "the prediction is made at the scan, from the image and the\nclinical record available at that moment",
            ha="center", fontsize=7.4, color=INK)
    fig.savefig(f"{A.out}/Fig1_cohort.png", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Fig1")


# ------------------------------------------------------------------ FIGURE 2
def figure2():
    fig, ax = plt.subplots(figsize=(8.6, 3.3)); clean(ax)
    ax.text(.5, 1.02, "Routine enterography  →  automated phenotyping  →  individualized prognosis",
            ha="center", fontsize=8.6, weight="bold", color=INK)
    ax.add_patch(Rectangle((.225, .05), .40, .80, fc="#F7F9FA", ec=LIGHT, lw=.8, zorder=0))
    ax.text(.425, .875, "Stage 1  ·  detection", ha="center", fontsize=7.2, weight="bold", color=TEAL)
    ax.add_patch(Rectangle((.645, .05), .355, .80, fc="#FBF7EF", ec=LIGHT, lw=.8, zorder=0))
    ax.text(.8225, .875, "Stage 2  ·  prognosis", ha="center", fontsize=7.2, weight="bold", color=AMBER)

    box(ax, .005, .53, .20, .20, "MR enterography\nT2 + post-contrast T1\n16 slices, 224×224",
        fc="#EDF2F8", ec=BLUE, fs=6.5)
    box(ax, .005, .19, .20, .20, "CT enterography\nTotalSegmentator bowel\nlocalization → 16 slices",
        fc="#EDF2F8", ec=BLUE, fs=6.5)
    arrow(ax, .205, .63, .235, .55); arrow(ax, .205, .29, .235, .40)

    box(ax, .235, .42, .16, .16, "frozen DINOv3-B\n+ LoRA (8.5%)", fc="white", ec=TEAL, fs=6.5)
    box(ax, .235, .20, .16, .15, "modality token\n+ FiLM", fc="white", ec=TEAL, fs=6.5)
    arrow(ax, .315, .42, .315, .355)
    box(ax, .415, .22, .19, .40,
        "10 finding-specific\ngated-attention\nMIL heads\n\n16 slices → 1 bag\n\nfistula · stenosis\nwall thickening\ninflammation · …",
        fc="white", ec=TEAL, fs=6.4)
    arrow(ax, .395, .50, .415, .46)
    arrow(ax, .605, .42, .650, .44)
    box(ax, .652, .28, .098, .34, "10 imaging\nbiomarkers\n+\n13 clinical\nvariables", fc="white", ec=AMBER, fs=6.2)
    arrow(ax, .750, .53, .772, .63)
    arrow(ax, .750, .37, .772, .29)
    box(ax, .772, .555, .102, .21, "interpretable\nelastic-net Cox\nsurvival model", fc="white", ec=AMBER, fs=6.0)
    box(ax, .772, .155, .102, .21, "TabFM\ndiscrete-time\nsurvival model", fc="white", ec=AMBER, fs=6.0)
    arrow(ax, .874, .66, .894, .66)
    arrow(ax, .874, .26, .894, .26)
    box(ax, .894, .52, .102, .26,
        "calibrated\nevent-free curves\n+ hazard ratios\nsurgery · steroid ·\nbiologic switch",
        fc="white", ec=RED, fs=5.5)
    box(ax, .894, .155, .102, .21, "nonlinear\nsurgical-risk\nranking", fc="white", ec=BLUE, fs=6.0)
    fig.savefig(f"{A.out}/Fig2_pipeline.png", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Fig2")


# ------------------------------------------------------------------ FIGURE 3
def figure3():
    mr = D["detection"]["unified_A2"]["mr"]["per_finding"]
    ct = D["detection"]["unified_A2"]["ct"]["per_finding"]
    order = INFLAM + DAMAGE
    fig = plt.figure(figsize=(7.2, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.62, left=0.17, right=0.97,
                          top=0.90, bottom=0.14)

    ax = fig.add_subplot(gs[0]); panel_tag(ax, "a", -0.62, 1.10)
    M = np.full((len(order), 2), np.nan)
    for i, l in enumerate(order):
        if mr.get(l): M[i, 0] = mr[l]["auc"]
        if ct.get(l): M[i, 1] = ct[l]["auc"]
    im = ax.imshow(M, cmap="YlGnBu", vmin=0.60, vmax=0.88, aspect="auto")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["MRE", "CTE"], fontsize=8, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([PRETTY[l] for l in order], fontsize=7, color=INK)
    for i in range(len(order)):
        for j in range(2):
            if np.isnan(M[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color=MUTED)
            else:
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.8,
                        color="white" if M[i, j] > 0.79 else INK)
    ax.axhline(len(INFLAM) - .5, color=INK, lw=1.4)
    ax.text(-1.85, (len(INFLAM) - 1) / 2, "inflammatory", rotation=90, va="center", ha="center",
            fontsize=6.6, color=TEAL, weight="bold")
    ax.text(-1.85, len(INFLAM) + 1, "structural /\npenetrating", rotation=90, va="center",
            ha="center", fontsize=6.6, color=RED, weight="bold")
    ax.set_title("Per-finding AUC", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.10, orientation="horizontal",
                      location="bottom")
    cb.ax.tick_params(labelsize=6); cb.outline.set_edgecolor(LIGHT)
    cb.set_label("AUC", fontsize=6.5)

    ax = fig.add_subplot(gs[1]); panel_tag(ax, "b", -0.20, 1.10)
    y = 0; yt, yl = [], []
    for l in order:
        for src, res, c, off in [("MRE", mr, BLUE, +0.16), ("CTE", ct, AMBER, -0.16)]:
            r = res.get(l)
            if not r: continue
            ax.plot([r["ci"][0], r["ci"][1]], [y + off, y + off], color=c, lw=1.5, solid_capstyle="butt")
            ax.plot([r["auc"]], [y + off], "o", ms=4.2, color=c, zorder=3)
        yt.append(y); yl.append(PRETTY[l]); y += 1
    ax.axvline(0.5, color=MUTED, ls=":", lw=.9)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("AUC (95% CI)", fontsize=7.5)
    ax.set_xlim(0.42, 1.0)
    ax.axhline(len(INFLAM) - .5, color=LIGHT, lw=1)
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="-", label=f"MRE (n={D['detection']['unified_A2']['mr']['n_studies']})"),
                       Line2D([], [], color=AMBER, marker="o", ls="-", label=f"CTE (n={D['detection']['unified_A2']['ct']['n_studies']})")],
              fontsize=6.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.set_title("Discrimination with 95% confidence intervals", loc="left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(f"{A.out}/Fig3_detection.png", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Fig3")


# ------------------------------------------------------------------ FIGURE 4
def figure4():
    uvs = D["detection"]["unified_vs_specialist"]
    ladder = json.load(open(f"{A.assets}/data/dsbn_ladder_results.json"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.42))

    ax = axes[0]; panel_tag(ax, "a", -0.10, 1.18)
    for i, mod in enumerate(["mr", "ct"]):
        u = uvs[mod]
        ax.plot([u["delta_ci"][0], u["delta_ci"][1]], [i, i], color=INK, lw=1.6)
        ax.plot([u["delta_unified_minus_specialist"]], [i], "o", ms=6,
                color=TEAL if u["delta_ci"][0] > 0 else GREY, zorder=3)
        ax.text(u["delta_ci"][1] + 0.006, i,
                f"{u['delta_unified_minus_specialist']:+.3f}".replace("-", "\u2212"), ha="left", va="center",
                fontsize=6.6, color=INK)
    ax.axvline(0, color=RED, ls="--", lw=.9)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["MRE test set", "CTE test set"], fontsize=7.2)
    ax.set_ylim(-.6, 1.6); ax.invert_yaxis()
    ax.set_xlabel("Δ macro-AUC, unified − specialist", fontsize=7)
    ax.set_title("One model vs two specialists", loc="left", fontsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    ax = axes[1]; panel_tag(ax, "b", -0.10, 1.18)
    names = list(ladder.keys())
    for j, mod in enumerate(["mr", "ct"]):
        c = BLUE if mod == "mr" else AMBER
        for i, n in enumerate(names):
            v, lo, hi = ladder[n][mod]
            ax.plot([lo, hi], [i + (0.16 if mod == "mr" else -0.16)] * 2, color=c, lw=1.5)
            ax.plot([v], [i + (0.16 if mod == "mr" else -0.16)], "o", ms=4.2, color=c, zorder=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n.replace("token+FiLM+DSBN", "token+FiLM\n+DSBN") for n in names], fontsize=6.8)
    ax.invert_yaxis(); ax.set_xlabel("macro-AUC (95% CI)", fontsize=7)
    ax.set_title("Modality conditioning ladder", loc="left", fontsize=8)
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="-", label="MRE"),
                       Line2D([], [], color=AMBER, marker="o", ls="-", label="CTE")],
              fontsize=6.4, frameon=False, loc="lower left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    ax = axes[2]; panel_tag(ax, "c", -0.10, 1.18)
    u_mr = D["detection"]["unified_A2"]["mr"]; s_mr = D["detection"]["specialists"]["mr"]
    pairs = [("MR-only\ntraining", s_mr["macro_auc"], s_mr["macro_ci"], GREY),
             ("joint CT+MR\ntraining", u_mr["macro_auc"], u_mr["macro_ci"], TEAL)]
    for i, (lab, v, ci, c) in enumerate(pairs):
        ax.plot([ci[0], ci[1]], [i, i], color=c, lw=1.6)
        ax.plot([v], [i], "o", ms=6, color=c, zorder=3)
        ax.text(v, i - .28, f"{v:.3f}", ha="center", fontsize=6.6)
    ax.set_yticks([0, 1]); ax.set_yticklabels([p[0] for p in pairs], fontsize=7)
    ax.set_ylim(-.6, 1.6); ax.invert_yaxis()
    ax.set_xlabel("MRE macro-AUC (95% CI)", fontsize=7)
    ax.set_title("Leave-one-modality-out", loc="left", fontsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(f"{A.out}/Fig4_unified.png", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Fig4")


# ------------------------------------------------------------------ KM helper
def km_panel(ax, csv, title, colors=(GREEN, AMBER, RED)):
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test
    d = pd.read_csv(csv)
    order = ["LOW", "MEDIUM", "HIGH"]
    at_risk = []
    grid = [0, 2, 4, 6, 8, 10]
    for g, c in zip(order, colors):
        s = d[d.tertile == g]
        k = KaplanMeierFitter().fit(s.t, s.e, label=g.capitalize())
        k.plot_survival_function(ax=ax, ci_show=False, color=c, lw=1.6)
        at_risk.append([int((s.t >= u).sum()) for u in grid])
    p = multivariate_logrank_test(d.t, d.tertile, d.e).p_value
    ax.set_xlim(0, 10); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Years from imaging", fontsize=7.5)
    ax.set_ylabel("Event-free probability", fontsize=7.5)
    ax.set_title(title, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", title="Predicted risk",
              title_fontsize=6.5)
    ax.text(.98, .04, f"log-rank P {'< 0.001' if p < 1e-3 else f'= {p:.3f}'}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color=INK)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xticks(grid)
    trans = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(-0.06, -0.21, "No. at risk", transform=ax.transAxes, fontsize=5.6,
            color=INK, weight="bold", va="top", ha="right")
    for i, (g, c, row) in enumerate(zip(("Low", "Medium", "High"), colors, at_risk)):
        y = -0.28 - i * 0.055
        ax.text(-0.06, y, g, transform=ax.transAxes, fontsize=5.6, color=c,
                weight="bold", va="top", ha="right")
        for u, v in zip(grid, row):
            ax.text(u, y, f"{v:,}", transform=trans, fontsize=5.4, color=c,
                    va="top", ha="center")
    return p


# ------------------------------------------------------------------ FIGURE 5
def figure5():
    s = D["stage2"]["surgery"]
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.12], hspace=0.62, wspace=0.34,
                          left=0.10, right=0.97, top=0.93, bottom=0.09)

    ax = fig.add_subplot(gs[0, 0]); panel_tag(ax, "a", -0.22, 1.22)
    _d = os.path.dirname(os.path.abspath(A.json))
    NCX = json.load(open(f"{_d}/nestedcv_cox_cd.json"))["surgery"]
    TFM = json.load(open(f"{_d}/tabfm_default_grid.json"))
    rows = [
        ("TabFM survival\nmodel", TFM["A_default_a2"], TFM["B_default_nested"], AMBER),
        ("Combined Cox", s["combined"]["combined"], NCX["combined"], RED),
        ("Imaging Cox", s["imaging_only"]["combined"], NCX["imaging"], TEAL),
        ("Clinical Cox", s["clinical_only"]["combined"], NCX["clinical"], GREY),
    ]
    for i, (lab, prim, nest, c) in enumerate(rows):
        v, ci = prim["pooled"], prim.get("ci")
        if ci: ax.plot([ci[0], ci[1]], [i - .16, i - .16], color=c, lw=1.8)
        ax.plot([v], [i - .16], "o", ms=5.8, color=c, zorder=3)
        ax.text(v, i - .42, f"{v:.3f}", ha="center", fontsize=6.8, weight="bold")
        nv, nci = nest["pooled"], nest.get("ci")
        if nci: ax.plot([nci[0], nci[1]], [i + .16, i + .16], color=c, lw=1.2, alpha=.55)
        ax.plot([nv], [i + .16], "o", ms=5.8, mfc="white", mec=c, mew=1.4, zorder=3)
        ax.text((nci[0] if nci else nv) - .004, i + .16, f"{nv:.3f}", ha="right", va="center",
                fontsize=6.2, color=MUTED)
    ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    lo = min(min(r[2].get("ci", [r[2]["pooled"]])[0], r[1].get("ci", [r[1]["pooled"]])[0]) for r in rows); ax.set_xlim(lo - 0.03, ax.get_xlim()[1])
    ax.set_ylim(-.75, 3.75); ax.invert_yaxis()
    ax.set_xlabel("Surgery C-index (95% CI)", fontsize=7.5)
    ax.set_title("Prognostic models, primary and nested", loc="left")
    ax.legend(handles=[Line2D([], [], color=INK, marker="o", ls="", ms=5, label="primary analysis"),
                       Line2D([], [], color=INK, marker="o", mfc="white", ls="", ms=5,
                              label="fully nested (end-to-end)")],
              fontsize=6.2, frameon=False, loc="lower right", handletextpad=.3)
    for k in ("top", "right"): ax.spines[k].set_visible(False)

    ax = fig.add_subplot(gs[0, 1]); panel_tag(ax, "b", -0.20, 1.22)
    km_panel(ax, f"{A.assets}/km_tertiles_surgery.csv", "Risk stratification, surgery")

    ax = fig.add_subplot(gs[1, :]); panel_tag(ax, "c", -0.09, 1.14)
    hr = D["hazard_ratios"]["surgery"]
    items = [(k, v) for k, v in hr.items() if v["p"] < 0.05]
    items.sort(key=lambda kv: kv[1]["hr"])
    ys = np.arange(len(items))
    for i, (k, v) in enumerate(items):
        c = TEAL if v["source"] == "imaging" else BLUE
        ax.plot([v["ci"][0], v["ci"][1]], [i, i], color=c, lw=1.5)
        ax.plot([v["hr"]], [i], "o" if v["source"] == "imaging" else "s", ms=4.6, color=c, zorder=3)
    ax.axvline(1.0, color=RED, ls="--", lw=.9)
    ax.set_yticks(ys)
    ax.set_yticklabels([nice(v) for _, v in items], fontsize=6.8)
    ax.set_xlabel("Hazard ratio per 1 SD (95% CI)", fontsize=7.5)
    ax.set_title("What the surgery model relies on", loc="left")
    ax.legend(handles=[Line2D([], [], color=TEAL, marker="o", ls="-", label="imaging biomarker"),
                       Line2D([], [], color=BLUE, marker="s", ls="-", label="clinical variable")],
              fontsize=6.5, frameon=False, loc="lower right")
    for k in ("top", "right"): ax.spines[k].set_visible(False)
    fig.savefig(f"{A.out}/Fig5_prognosis.png", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Fig5")


# ------------------------------------------------------------------ FIGURE 6
def figure6():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.45, width_ratios=[1.25, 1]))
    ax = axes[0]; panel_tag(ax, "a", -0.30, 1.28)
    y, yt, yl = 0, [], []
    for o in ["surgery", "steroid", "biologic"]:
        r = D["stage2"][o]["combined"]
        for key, lab, c in [("combined", "combined", INK), ("mr", "MRE subset", BLUE), ("ct", "CTE subset", AMBER)]:
            ci = r[key]["ci"]; v = r[key]["pooled"]
            ax.plot([ci[0], ci[1]], [y, y], color=c, lw=1.5)
            ax.plot([v], [y], "o", ms=4.6, color=c, zorder=3)
            yt.append(y)
            yl.append(f"{OUTLABEL[o]}, {lab}" if key == "combined" else f"     {lab}")
            y += 1
        y += 0.8
    ax.axvline(0.5, color=MUTED, ls=":", lw=.8)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.8); ax.invert_yaxis()
    ax.set_xlabel("C-index (95% CI)", fontsize=7.5); ax.set_xlim(0.40, 0.90)
    ax.set_title("Prognosis by outcome and modality", loc="left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    ax = axes[1]; panel_tag(ax, "b", -0.24, 1.28)
    sp = D["stage2_unified_vs_specialist"]
    y, yt, yl = 0, [], []
    for o in ["surgery", "steroid", "biologic"]:
        for src, c, m in [("unified", TEAL, "o"), ("specialist", GREY, "s")]:
            v = sp[o][src]["combined"]["pooled"]
            sdv = sp[o]["unified"]["combined"]["fold_sd"]
            ax.plot([v - sdv, v + sdv], [y, y], color=c, lw=1.4)
            ax.plot([v], [y], m, ms=4.6, color=c, zorder=3)
            yt.append(y); yl.append(f"{OUTLABEL[o]}, {src}"); y += 1
        y += 0.7
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.6); ax.invert_yaxis()
    ax.set_xlabel("Stage-2 C-index (± fold-to-fold SD)", fontsize=7.2)
    ax.set_title("Unified vs specialist biomarkers", loc="left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(f"{A.out}/Fig6_modality.png", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Fig6")


# ------------------------------------------------------------------ FIGURE 7
def figure7():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.42))
    ax = axes[0]; panel_tag(ax, "a", -0.10, 1.18)
    lo = D["loco_surgery"]["all_modalities"]["combined"]
    lo = {**lo, "sd": lo["sd_population"]}
    cents = list(lo["per_center"].items())
    for i, (c, v) in enumerate(cents):
        ax.plot([v["ci95"][0], v["ci95"][1]], [i, i], color=BLUE, lw=1.5)
        ax.plot([v["c_index"]], [i], "o", ms=5, color=BLUE, zorder=3)
    i = len(cents)
    ax.plot([lo["mean"] - lo["sd"], lo["mean"] + lo["sd"]], [i, i], color=INK, lw=2)
    ax.plot([lo["mean"]], [i], "D", ms=5.5, color=INK, zorder=3)
    CENTRE_ANON = {}   # centre labels are already anonymized in the inputs
    ax.set_yticks(range(i + 1))
    ax.set_yticklabels([f"{CENTRE_ANON.get(c, c)}\nn={v['n']:,}, {v['events']} ev" for c, v in cents]
                       + ["Mean ± SD"], fontsize=6.2)
    for i, (c, v) in enumerate(cents):
        if v.get("n_ct"):
            ax.text(v["c_index"], i + .34, f"{v['n_ct']:,} CTE, none in training",
                    ha="center", fontsize=5.6, color=RED)
    ax.invert_yaxis(); ax.axvline(0.5, color=MUTED, ls=":", lw=.8)
    ax.set_xlabel("Held-out-centre surgery C-index", fontsize=7)
    ax.set_title("Internal-external validation", loc="left", fontsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    ax = axes[1]; panel_tag(ax, "b", -0.10, 1.18)
    ax.plot([0, .6], [0, .6], color=MUTED, ls="--", lw=.9)
    cols = {"1.0": GREEN, "3.0": AMBER, "5.0": RED}
    for h, r in D["calibration"]["surgery"]["horizons"].items():
        if r.get("decile_predicted"):
            ax.plot(r["decile_predicted"], r["decile_observed"], "o-", ms=3.5, lw=1.2,
                    color=cols.get(h, GREY), label=f"{float(h):.0f} year")
    ax.set_xlabel("Predicted surgery risk", fontsize=7.2)
    ax.set_ylabel("Observed (Kaplan-Meier)", fontsize=7.2)
    ax.set_title("Calibration", loc="left", fontsize=8)
    ax.legend(fontsize=6.3, frameon=False, loc="upper left")
    ibs = D["calibration"]["surgery"]["ibs"]
    ax.text(.97, .06, f"IBS {ibs:.3f}", transform=ax.transAxes, ha="right", fontsize=7, color=INK)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    ax = axes[2]; panel_tag(ax, "c", -0.10, 1.18)
    c5 = D["dca"]["surgery"]["5.0"]
    th = [r["threshold"] for r in c5["curve"]]
    ax.plot(th, [r["model"] for r in c5["curve"]], "-o", ms=3.4, color=GREEN, lw=1.5, label="Model")
    ax.plot(th, [r["treat_all"] for r in c5["curve"]], "--", color=GREY, lw=1.2, label="Treat all")
    ax.axhline(0, color=RED, lw=1.0, ls=":", label="Treat none")
    ax.set_xlabel("Threshold probability", fontsize=7.2)
    ax.set_ylabel("Net benefit", fontsize=7.2)
    ax.set_title("Decision-curve analysis, 5 years", loc="left", fontsize=8)
    ax.legend(fontsize=6.3, frameon=False, loc="upper right")
    ax.set_ylim(-0.12, max(r["model"] for r in c5["curve"]) * 1.35)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(f"{A.out}/Fig7_validation.png", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Fig7")


# ------------------------------------------------------------------ FIGURE 8
CARD_INFL = ["ileum_inflammation", "ileum_wall_enhancement", "ileum_wall_thickness", "ileum_dwi",
             "ileum_comb_sign", "colon_inflammation", "ileum_mesenteric_edema"]
CARD_DAMG = ["ileum_stenosis", "ileum_pre_stenotic_dil", "ileum_fistula"]
TCOL = {"LOW": "#2E8B57", "MEDIUM": "#E0A008", "HIGH": "#B4453C"}


def _card_bars(ax, preds, keys, title, accent):
    items = [(PRETTY[k], float(preds[k])) for k in keys]
    y = list(range(len(items)))[::-1]
    for yi, (lab, v) in zip(y, items):
        on = v >= 0.5
        ax.barh(yi, v, height=0.62, color=accent if on else "#C7D0D8", zorder=3)
        ax.text(v + .03, yi, f"{v*100:.0f}%", va="center", ha="left", fontsize=5.6,
                fontweight="bold", color=accent if on else INK, zorder=4)
    ax.set_xlim(0, 1.24); ax.set_ylim(-0.6, len(items) - 0.4)
    ax.axvline(0.5, color=MUTED, ls=":", lw=.7, zorder=2)
    ax.set_yticks(y); ax.set_yticklabels([l for l, _ in items], fontsize=5.8, color=INK)
    ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "50%", "100%"], fontsize=5.2, color=INK)
    ax.set_title(title, loc="left", fontsize=6.4, fontweight="bold", pad=3)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)


def figure8():
    import csv, math
    from PIL import Image as PILImage
    man = {r["acc"]: r for r in json.load(open(f"{A.assets}/patients/manifest.json"))}
    rows = list(csv.DictReader(open(f"{A.assets}/km_tertiles_surgery.csv")))
    data = [(float(r["risk"]), float(r["t"]), r["e"].strip().lower() in ("true", "1", "1.0")) for r in rows]
    H = 0.0
    for et in sorted(set(t for rk, t, e in data if e and t <= 5.0)):
        d = sum(1 for rk, t, e in data if e and t == et)
        den = sum(math.exp(rk) for rk, t, e in data if t >= et)
        if den > 0: H += d / den
    r5 = lambda rk: 1 - math.exp(-H * math.exp(rk))

    cases = [("ID_REDACTED_01", "MRE, high predicted risk"),
             ("ID_REDACTED_03", "MRE, medium predicted risk"),
             ("ID_REDACTED_07", "CTE, high predicted risk"),
             ("ID_REDACTED_10", "CTE, medium predicted risk"),
             ("ID_REDACTED_06", "CTE, low predicted risk")]
    fig = plt.figure(figsize=(7.2, 10.4))
    g = fig.add_gridspec(3, 4, hspace=0.30, wspace=0.60, left=0.015, right=0.985, top=0.98, bottom=0.03)
    outer = [g[0, 0:2], g[0, 2:4], g[1, 0:2], g[1, 2:4], g[2, 1:3]]
    for (acc, title), tag, spec in zip(cases, "abcde", outer):
        rec = man[acc]
        preds = rec["preds"]
        risk5 = r5(rec["risk"])
        inner = spec.subgridspec(3, 2, height_ratios=[0.22, 0.95, 0.83], width_ratios=[0.88, 1.05],
                                 hspace=0.55, wspace=1.05)
        hax = fig.add_subplot(inner[0, :]); hax.axis("off")
        hax.set_xlim(0, 1); hax.set_ylim(0, 1)
        hax.text(-0.02, 1.02, tag, fontsize=11, weight="bold", ha="right", va="top")
        hax.text(0.01, 1.0, title, fontsize=7.8, fontweight="bold", va="top")
        chip = TCOL[rec["tertile"]]
        hax.text(0.01, 0.28, f"{rec['tertile']} RISK  ·  predicted 5-year surgery risk {risk5*100:.0f}%",
                 fontsize=6.2, fontweight="bold", color="white", va="center",
                 bbox=dict(boxstyle="round,pad=0.32", fc=chip, ec="none"))
        pngs = [f for f in sorted(os.listdir(f"{A.assets}/patients/{acc}")) if f.endswith(".png")]
        iax = fig.add_subplot(inner[1:, 0])
        img = np.array(PILImage.open(f"{A.assets}/patients/{acc}/{pngs[len(pngs)//2]}").convert("L"))
        if rec["modality"] == "mr":
            img = np.flipud(img)  # display-only orientation fix, as in the defense deck (2026-10-05)
        iax.imshow(img, cmap="gray"); iax.axis("off")
        accent = BLUE if rec["modality"] == "mr" else AMBER
        infl = [k for k in CARD_INFL if not (rec["modality"] == "ct" and k == "ileum_dwi")]
        _card_bars(fig.add_subplot(inner[1, 1]), preds, infl, "Inflammation", TEAL)
        _card_bars(fig.add_subplot(inner[2, 1]), preds, CARD_DAMG, "Structural damage", accent)
    fig.savefig(f"{A.out}/Fig8_patients.png", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Fig8")


# ------------------------------------------------------- FIGURE 3c + attention sheets
NPZ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attention_npz")


def _attn_panel(ax, key, meta, box=True):
    from PIL import Image as PILImage
    z = np.load(os.path.join(NPZ_DIR, key + ".npz"))
    orig, cam = z["orig"].astype(float), z["cam"].astype(float)
    if meta.get("modality") == "mr":
        # stored MR slices have reversed row order (pelvis up); flip for display only (2026-10-05)
        orig, cam = np.flipud(orig), np.flipud(cam)
    H, W = orig.shape
    c = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
    up = np.array(PILImage.fromarray((c * 255).astype(np.uint8)).resize((W, H), PILImage.BILINEAR)) / 255.0
    ax.imshow(orig, cmap="gray", vmin=orig.min(), vmax=orig.max())
    rgba = matplotlib.colormaps["magma"](up)
    rgba[..., 3] = np.clip((up - 0.35) / 0.45, 0, 1) * 0.7
    ax.imshow(rgba)
    if box:
        mask = c >= 0.55
        seed = np.unravel_index(np.argmax(c), c.shape)
        blob, stack = {seed}, [seed]
        while stack:
            i, j = stack.pop()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (i + di, j + dj)
                if 0 <= q[0] < c.shape[0] and 0 <= q[1] < c.shape[1] and q not in blob and mask[q]:
                    blob.add(q); stack.append(q)
        ii = [p[0] for p in blob]; jj = [p[1] for p in blob]
        sy, sx = H / c.shape[0], W / c.shape[1]
        ax.add_patch(Rectangle((min(jj) * sx - 4, min(ii) * sy - 4),
                               (max(jj) - min(jj) + 1) * sx + 8, (max(ii) - min(ii) + 1) * sy + 8,
                               fill=False, ec=TEAL, lw=1.6))
    ax.text(0.03, 0.05, f"p = {meta['prob']:.2f}", transform=ax.transAxes, fontsize=6.4,
            color="white", bbox=dict(boxstyle="square,pad=0.25", fc="#1A2733", ec="none", alpha=0.85))
    ax.axis("off")


def figure3c():
    meta = json.load(open(os.path.join(NPZ_DIR, "meta.json")))
    cases = [("ID_REDACTED_01_ileum_fistula", "MRE · fistula"),
             ("ID_REDACTED_11_ileum_stenosis", "MRE · stenosis"),
             ("ID_REDACTED_12_ileum_fistula", "CTE · fistula"),
             ("ID_REDACTED_13_ileum_stenosis", "CTE · stenosis")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.15), gridspec_kw=dict(wspace=0.06, left=0.01, right=0.99,
                                                                          top=0.86, bottom=0.02))
    for ax, (key, title) in zip(axes, cases):
        _attn_panel(ax, key, meta[key])
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold")
    fig.savefig(f"{A.out}/Fig3c_attention.png", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Fig3c")


def figureS_attention():
    meta = json.load(open(os.path.join(NPZ_DIR, "meta.json")))
    for modality, fname in (("mr", "FigS_attention_mr"), ("ct", "FigS_attention_ct")):
        keys = [(k, m) for k, m in meta.items() if m["modality"] == modality]
        keys.sort(key=lambda km: LABELS.index(km[1]["finding"]))
        n = len(keys)
        fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.6), gridspec_kw=dict(wspace=0.05, hspace=0.34,
                                                                             left=0.01, right=0.99,
                                                                             top=0.92, bottom=0.02))
        for ax in axes.ravel()[n:]: ax.axis("off")
        for ax, (key, m) in zip(axes.ravel(), keys):
            _attn_panel(ax, key, m, box=False)
            ax.set_title(f"{PRETTY[m['finding']]}", loc="left", fontsize=6.6, fontweight="bold")
        fig.savefig(f"{A.out}/{fname}.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print("FigS attention sheets")


# ------------------------------------------------------------------ SUPPLEMENTARY
def supplementary():
    # S: KM for the two secondary outcomes
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(wspace=0.30, bottom=0.32))
    km_panel(axes[0], f"{A.assets}/data/km_tertiles_steroid.csv", "Steroid dependence")
    km_panel(axes[1], f"{A.assets}/data/km_tertiles_biologic.csv", "Biologic switch")
    fig.savefig(f"{A.out}/FigS_km_secondary.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # S: feature pathway heatmap across the three outcomes
    feats = [f"pred_{l}" for l in LABELS] + [c for c in D["hazard_ratios"]["surgery"]
                                             if c.startswith("clinical_")]
    M = np.zeros((len(feats), 3))
    for j, o in enumerate(["surgery", "steroid", "biologic"]):
        for i, f in enumerate(feats):
            M[i, j] = D["hazard_ratios"][o][f]["coef"]
    lim = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(4.4, 6.0))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels([OUTLABEL[o] for o in ["surgery", "steroid", "biologic"]],
                                                fontsize=7, rotation=20, ha="right")
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([nice(D["hazard_ratios"]["surgery"][f]) for f in feats], fontsize=6.4)
    ax.axhline(len(LABELS) - .5, color=INK, lw=1.3)
    for i in range(len(feats)):
        for j in range(3):
            ax.text(j, i, f"{np.exp(M[i, j]):.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if abs(M[i, j]) > lim * .55 else INK)
    ax.set_title("Standardized Cox coefficients (cells: HR per 1 SD)", loc="left", fontsize=7.6)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6)
    fig.savefig(f"{A.out}/FigS_feature_pathways.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # S: DCA at several horizons
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.34))
    for ax, h in zip(axes, ["1.0", "3.0", "5.0"]):
        c = D["dca"]["surgery"].get(h)
        if not c: ax.axis("off"); continue
        th = [r["threshold"] for r in c["curve"]]
        ax.plot(th, [r["model"] for r in c["curve"]], "-o", ms=3, color=GREEN, lw=1.4, label="Model")
        ax.plot(th, [r["treat_all"] for r in c["curve"]], "--", color=GREY, lw=1.1, label="Treat all")
        ax.axhline(0, color=RED, ls=":", lw=1.0, label="Treat none")
        ax.set_title(f"{float(h):.0f}-year horizon", loc="left", fontsize=8)
        ax.set_xlabel("Threshold probability", fontsize=7)
        ax.set_ylim(-0.10, max(r["model"] for r in c["curve"]) * 1.4)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Net benefit", fontsize=7)
    axes[0].legend(fontsize=6.2, frameon=False)
    fig.savefig(f"{A.out}/FigS_dca_horizons.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("supplementary figures")


for fn in (figure1, figure2, figure3, figure3c, figure4, figure5, figure6, figure7, figure8,
           figureS_attention, supplementary):
    try:
        fn()
    except Exception as ex:
        print(f"!! {fn.__name__} failed: {type(ex).__name__}: {ex}")
print("done ->", A.out)
