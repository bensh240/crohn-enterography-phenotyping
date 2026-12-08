#!/usr/bin/env python3
"""npj DM revision R1: main and supplementary figures whose content changed in the revision.

Style and helpers come from the figure generator of record (paper/npjdm/make_paper_figures.py, main checkout),
exec'd unchanged with the v3 paper_numbers.json (used only for Fig. 6b, the unified-versus-specialist comparison,
which was not repeated in the revision). Every plotted value comes from:
  server_json/                     nested_full_img_stage2.json, heldout_full_prod_seeds.json, heldout_full_loco_*.json,
                                   revx_A23.json, revx_A43.json, nested_full_img_cpu_A9.json / A10.json, revx_A35.json,
                                   fig_r1_inputs.json, fig_r1_extra.json (revision_extra/fig_r1_*.py, jobs 20173/20174)
  $R1_SCRATCH/fig_r1/              per_exam.csv (no identifiers) and cases_fig8.json (patient-level, never committed)
  $R1_SCRATCH/assets/patients/     the input slices of the five Fig. 8 cases
Figures written to out/figures_r1/: Fig3_detection, Fig5_prognosis, Fig6_modality, Fig7_validation, Fig8_patients,
FigS_km_secondary (S1), FigS_feature_pathways (S2), FigS_dca_horizons (S3), FigS_roc_mr (S4), FigS_roc_ct (S5).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
WT = os.path.abspath(os.path.join(ROOT, "..", ".."))
MAIN = os.path.abspath(os.path.join(WT, "..", "..", ".."))
GEN = os.path.join(MAIN, "paper", "npjdm", "make_paper_figures.py")
SJ = os.path.join(ROOT, "server_json")
SCR = os.environ.get("R1_SCRATCH", "/path/to/figure_inputs")
OUT = os.path.join(ROOT, "out", "figures_r1")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ generator helpers (style of record)
src = open(GEN).read().split("for fn in (figure1, figure2")[0]
sys.argv = ["make_paper_figures.py", "--json", os.path.join(WT, "update_v3", "server_v3", "paper_numbers.json"),
            "--assets", os.path.join(SCR, "assets"), "--out", OUT]
G = {"__file__": GEN, "__name__": "paperfigs"}
exec(compile(src, GEN, "exec"), G)
plt, Line2D, D = G["plt"], G["Line2D"], G["D"]
INK, MUTED, LIGHT, TEAL, BLUE, AMBER, RED, GREEN, GREY = (G[k] for k in
                                                          "INK MUTED LIGHT TEAL BLUE AMBER RED GREEN GREY".split())
PRETTY, CLIN_PRETTY, INFLAM, DAMAGE, OUTLABEL = G["PRETTY"], G["CLIN_PRETTY"], G["INFLAM"], G["DAMAGE"], G["OUTLABEL"]
panel_tag, km_panel, card_bars = G["panel_tag"], G["km_panel"], G["_card_bars"]

J = lambda f: json.load(open(os.path.join(SJ, f)))
NS, PROD, A23, A43 = J("nested_full_img_stage2.json"), J("heldout_full_prod_seeds.json"), J("revx_A23.json"), J("revx_A43.json")
A9, A10, A35 = J("nested_full_img_cpu_A9.json"), J("nested_full_img_cpu_A10.json"), J("revx_A35.json")
FI, FX = J("fig_r1_inputs.json"), J("fig_r1_extra.json")
LOCO = {c: J(f"heldout_full_loco_{c}.json") for c in "ABC"}
PE = pd.read_csv(os.path.join(SCR, "fig_r1", "per_exam.csv"))
CASES = json.load(open(os.path.join(SCR, "fig_r1", "cases_fig8.json")))
OUTS = ["surgery", "steroid", "biologic"]
SEEDS = ["42", "43", "44"]


def spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def km_csv(o):
    d = PE[PE[f"tertile_{o}"].isin(["LOW", "MEDIUM", "HIGH"])][[f"t_{o}", f"e_{o}", f"tertile_{o}"]]
    d.columns = ["t", "e", "tertile"]
    p = os.path.join(SCR, "fig_r1", f"km_{o}.csv")
    d.to_csv(p, index=False)
    # gate: tertile 5-year incidence = A43
    from lifelines import KaplanMeierFitter
    for g, k in (("LOW", "low"), ("MEDIUM", "mid"), ("HIGH", "high")):
        s = d[d.tertile == g]
        inc = 1 - KaplanMeierFitter().fit(s.t, s.e).predict(5.0)
        assert abs(inc - A43[o]["km_5y_incidence"][k]) < 1e-9, (o, g)
    return p


# ------------------------------------------------------------------ Fig. 3a,b: detection, production seeds
def det_mean(m, l):
    return float(np.mean([PROD["per_seed"][s]["detection"]["CD"][m]["per_label"][l]["auc"] for s in SEEDS]))


TABLE2 = {("mr", "ileum_inflammation"): "0.720", ("ct", "ileum_inflammation"): "0.727",
          ("mr", "ileum_fistula"): "0.759", ("ct", "ileum_fistula"): "0.717",
          ("mr", "ileum_pre_stenotic_dil"): "0.802", ("ct", "ileum_comb_sign"): "0.808"}
for (m, l), v in TABLE2.items():
    assert f"{det_mean(m, l):.3f}" == v, (m, l, det_mean(m, l), v)


def figure3():
    order = INFLAM + DAMAGE
    s42 = FI["stage1"]["42"]
    fig = plt.figure(figsize=(7.2, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.62, left=0.17, right=0.97, top=0.90, bottom=0.14)
    ax = fig.add_subplot(gs[0]); panel_tag(ax, "a", -0.62, 1.10)
    M = np.full((len(order), 2), np.nan)
    for i, l in enumerate(order):
        M[i, 0] = det_mean("mr", l)
        if l != "ileum_dwi":
            M[i, 1] = det_mean("ct", l)
    im = ax.imshow(M, cmap="YlGnBu", vmin=0.60, vmax=0.88, aspect="auto")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["MRE", "CTE"], fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([PRETTY[l] for l in order], fontsize=7)
    for i in range(len(order)):
        for j in range(2):
            if np.isnan(M[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color=MUTED)
            else:
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.8,
                        color="white" if M[i, j] > 0.79 else INK)
    ax.axhline(len(INFLAM) - .5, color=INK, lw=1.4)
    ax.text(-1.85, (len(INFLAM) - 1) / 2, "inflammatory", rotation=90, va="center", ha="center", fontsize=6.6,
            color=TEAL, weight="bold")
    ax.text(-1.85, len(INFLAM) + 1, "structural /\npenetrating", rotation=90, va="center", ha="center",
            fontsize=6.6, color=RED, weight="bold")
    ax.set_title("Per-finding AUC, mean of 3 seeds", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.10, orientation="horizontal", location="bottom")
    cb.ax.tick_params(labelsize=6); cb.outline.set_edgecolor(LIGHT); cb.set_label("AUC", fontsize=6.5)

    ax = fig.add_subplot(gs[1]); panel_tag(ax, "b", -0.20, 1.10)
    y, yt, yl = 0, [], []
    for l in order:
        for m, c, off in (("mr", BLUE, +0.16), ("ct", AMBER, -0.16)):
            r = s42[m].get(l)
            if not r:
                continue
            ax.plot(r["ci"], [y + off] * 2, color=c, lw=1.5, solid_capstyle="butt")
            ax.plot([r["auc"]], [y + off], "o", ms=4.2, color=c, zorder=3)
        yt.append(y); yl.append(PRETTY[l]); y += 1
    ax.axvline(0.5, color=MUTED, ls=":", lw=.9)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("AUC (95% CI), seed 42", fontsize=7.5); ax.set_xlim(0.42, 1.0)
    ax.axhline(len(INFLAM) - .5, color=LIGHT, lw=1)
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="-", label=f"MRE (n={s42['mr']['n']})"),
                       Line2D([], [], color=AMBER, marker="o", ls="-", label=f"CTE (n={s42['ct']['n']})")],
              fontsize=6.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.set_title("Discrimination with 95% confidence intervals", loc="left"); spines(ax)
    fig.savefig(f"{OUT}/Fig3_detection.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ Fig. 5: prognosis (nested)
def hr_items(o, pmax=1.0):
    out = []
    for k, v in A23["hazard_ratios"]["combined9"][o]["terms"].items():
        lab = PRETTY[k[5:]] if k.startswith("pred_") else CLIN_PRETTY.get(k[9:], k[9:])
        if v["p"] < pmax:
            out.append((lab, v))
    return out


def figure5():
    s = NS["surgery"]
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.12], hspace=0.62, wspace=0.34, left=0.10, right=0.97,
                          top=0.93, bottom=0.09)
    ax = fig.add_subplot(gs[0, 0]); panel_tag(ax, "a", -0.22, 1.22)
    rows = [("Combined Cox", s["combined9"], RED), ("Imaging Cox", s["imaging9"], TEAL),
            ("Clinical Cox", s["clinical"], GREY), ("Enriched clinical", s["clinical_enriched"], BLUE),
            ("Enriched + imaging", s["combined9_enriched"], GREEN)]
    for i, (lab, r, c) in enumerate(rows):
        ax.plot(r["ci"], [i, i], color=c, lw=1.8); ax.plot([r["pooled"]], [i], "o", ms=5.8, color=c, zorder=3)
        ax.text(r["ci"][1] + .006, i, f"{r['pooled']:.3f}", va="center", fontsize=6.6, weight="bold")
    h = PROD["across_seeds"]["surgery_combined9"]
    i = len(rows)
    ax.plot([h["min"], h["max"]], [i, i], color=RED, lw=1.2, alpha=.6)
    ax.plot([h["mean"]], [i], "D", ms=5.4, mfc="white", mec=RED, mew=1.4, zorder=3)
    ax.text(h["max"] + .006, i, f"{h['mean']:.3f}", va="center", fontsize=6.6, color=MUTED)
    ax.set_yticks(range(i + 1))
    ax.set_yticklabels([r[0] for r in rows] + ["Combined, held-out\ntest (3 seeds, range)"], fontsize=6.8)
    ax.set_xlim(0.58, 0.83); ax.set_ylim(-.6, i + .6); ax.invert_yaxis()
    ax.set_xlabel("Surgery C-index (95% CI)", fontsize=7.5)
    ax.set_title("Fully nested validation", loc="left"); spines(ax)

    ax = fig.add_subplot(gs[0, 1]); panel_tag(ax, "b", -0.20, 1.22)
    p = km_panel(ax, km_csv("surgery"), "Risk stratification, surgery")
    assert np.isclose(p, A43["surgery"]["p"], rtol=1e-9, atol=0), (p, A43["surgery"]["p"])

    ax = fig.add_subplot(gs[1, :]); panel_tag(ax, "c", -0.09, 1.14)
    items = sorted(hr_items("surgery", 0.05), key=lambda kv: kv[1]["hr"])
    for i, (lab, v) in enumerate(items):
        c = TEAL if v["source"] == "imaging" else BLUE
        ax.plot(v["ci"], [i, i], color=c, lw=1.5)
        ax.plot([v["hr"]], [i], "o" if v["source"] == "imaging" else "s", ms=4.6, color=c, zorder=3)
    ax.axvline(1.0, color=RED, ls="--", lw=.9)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([lab for lab, _ in items], fontsize=6.8)
    ax.set_xlabel("Hazard ratio per 1 SD (95% CI)", fontsize=7.5)
    ax.set_title("What the surgery model relies on (P < 0.05)", loc="left")
    ax.legend(handles=[Line2D([], [], color=TEAL, marker="o", ls="-", label="imaging biomarker"),
                       Line2D([], [], color=BLUE, marker="s", ls="-", label="clinical variable")],
              fontsize=6.5, frameon=False, loc="lower right"); spines(ax)
    fig.savefig(f"{OUT}/Fig5_prognosis.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ Fig. 6: modality (a nested; b as submitted)
def figure6():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.45, width_ratios=[1.25, 1]))
    ax = axes[0]; panel_tag(ax, "a", -0.30, 1.28)
    y, yt, yl = 0, [], []
    for o in OUTS:
        r = NS[o]["combined9"]
        for key, lab, c in ((None, "all", INK), ("mr", "MRE subset", BLUE), ("ct", "CTE subset", AMBER)):
            v = r if key is None else r[key]
            ax.plot(v["ci"], [y, y], color=c, lw=1.5); ax.plot([v["pooled"]], [y], "o", ms=4.6, color=c, zorder=3)
            yt.append(y); yl.append(f"{OUTLABEL[o]}, all" if key is None else f"     {lab}"); y += 1
        y += 0.8
    ax.axvline(0.5, color=MUTED, ls=":", lw=.8)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.8); ax.invert_yaxis()
    ax.set_xlabel("C-index (95% CI), fully nested", fontsize=7.5); ax.set_xlim(0.40, 0.90)
    ax.set_title("Prognosis by outcome and modality", loc="left"); spines(ax)

    ax = axes[1]; panel_tag(ax, "b", -0.24, 1.28)
    sp = D["stage2_unified_vs_specialist"]
    y, yt, yl = 0, [], []
    for o in OUTS:
        for srcm, c, mk in (("unified", TEAL, "o"), ("specialist", GREY, "s")):
            v = sp[o][srcm]["combined"]["pooled"]; sdv = sp[o]["unified"]["combined"]["fold_sd"]
            ax.plot([v - sdv, v + sdv], [y, y], color=c, lw=1.4); ax.plot([v], [y], mk, ms=4.6, color=c, zorder=3)
            yt.append(y); yl.append(f"{OUTLABEL[o]}, {srcm}"); y += 1
        y += 0.7
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.6); ax.invert_yaxis()
    ax.set_xlabel("Stage-2 C-index (± fold-to-fold SD)", fontsize=7.2)
    ax.set_title("Unified vs specialist biomarkers*", loc="left"); spines(ax)
    fig.text(0.56, -0.04, "*submitted Stage-1 pipeline (not repeated in the revision)", fontsize=5.8, color=MUTED)
    fig.savefig(f"{OUT}/Fig6_modality.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ Fig. 7: LOCO, calibration, DCA
def figure7():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.46))
    ax = axes[0]; panel_tag(ax, "a", -0.10, 1.18)
    order = (("A", "Centre A"), ("B", "Centre B"), ("C", "Centre C"))
    for i, (c, lab) in enumerate(order):
        s = LOCO[c]["surgery"]
        ax.plot(s["combined9"]["ci"], [i, i], color=BLUE, lw=1.5)
        ax.plot([s["combined9"]["pooled"]], [i], "o", ms=5, color=BLUE, zorder=3)
        ax.plot([s["ref_nested_combined9"]["pooled"]], [i], "o", ms=5, mfc="white", mec=INK, mew=1.1, zorder=3)
    ax.set_yticks(range(3))
    ax.set_yticklabels([f"{lab}\nn={LOCO[c]['surgery']['n']:,}, {LOCO[c]['surgery']['events']} ev"
                        + ("\n(1,447 CTE)" if c == "C" else "") for c, lab in order], fontsize=6.2)
    ax.invert_yaxis(); ax.axvline(0.5, color=MUTED, ls=":", lw=.8); ax.set_xlim(0.48, 0.80)
    ax.set_xlabel("Surgery C-index", fontsize=7)
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="-", label="centre withheld (both stages)"),
                       Line2D([], [], color=INK, marker="o", mfc="white", ls="", label="fully nested, same exams")],
              fontsize=5.4, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22))
    ax.set_title("Leave-one-centre-out", loc="left", fontsize=8); spines(ax)

    ax = axes[1]; panel_tag(ax, "b", -0.10, 1.18)
    cal = FI["stage2"]["surgery"]["calibration_5y"]
    hi = max(cal["all"]["pred_quantiles"][-1], 0.5)
    ax.plot([0, hi], [0, hi], color=MUTED, ls="--", lw=.9)
    for key, c, lab in (("all", INK, "all"), ("mr", BLUE, "MRE"), ("ct", AMBER, "CTE")):
        ax.plot(cal[key]["curve_pred"], cal[key]["curve_obs"], color=c, lw=1.5 if key == "all" else 1.1,
                label=f"{lab} (ICI {A9['surgery'][key]['ici']:.3f})")
        assert abs(cal[key]["ici"] - A9["surgery"][key]["ici"]) < 1e-12
    dec = cal["all"]["deciles"]
    ax.plot([d["pred"] for d in dec], [d["obs"] for d in dec], "o", ms=2.8, color=INK, alpha=.55)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_xlabel("Predicted 5-year surgery risk", fontsize=7.2); ax.set_ylabel("Observed", fontsize=7.2)
    a = A9["surgery"]["all"]; ici_ci = A35["surgery"]["all"]["ici_ci"]
    ax.text(.98, .04, f"All: slope {a['slope']:.2f} ({a['slope_ci'][0]:.2f}–{a['slope_ci'][1]:.2f})\n"
            f"O/E {a['o_over_e']:.2f}; ICI {a['ici']:.3f}\n({ici_ci[0]:.3f}–{ici_ci[1]:.3f})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.6, color=INK)
    ax.legend(fontsize=5.6, frameon=False, loc="upper left")
    ax.set_title("Calibration at 5 years", loc="left", fontsize=8); spines(ax)

    ax = axes[2]; panel_tag(ax, "c", -0.10, 1.18)
    th = FI["config"]["thresholds"]; dc = FI["stage2"]["surgery"]["dca"]["5y"]
    assert np.allclose(dc["combined9"], A10["surgery"]["all"]["combined9"], atol=1e-12, rtol=0)
    assert f"{dc['combined9'][19]:.3f}" == "0.054" and f"{dc['clinical'][19]:.3f}" == "0.020"
    ax.plot(th, dc["combined9"], "-", color=GREEN, lw=1.6, label="Combined model")
    ax.plot(th, dc["clinical"], "-", color=BLUE, lw=1.2, label="Clinical only")
    ax.plot(th, dc["treat_all"], "--", color=GREY, lw=1.1, label="Treat all")
    ax.axhline(0, color=RED, lw=1.0, ls=":", label="Treat none")
    ax.set_xlabel("Threshold probability", fontsize=7.2); ax.set_ylabel("Net benefit", fontsize=7.2)
    ax.set_ylim(-0.05, max(dc["combined9"]) * 1.25); ax.set_xlim(0, 0.5)
    ax.legend(fontsize=5.6, frameon=False, loc="upper right")
    ax.set_title("Decision curve, 5 years", loc="left", fontsize=8); spines(ax)
    fig.savefig(f"{OUT}/Fig7_validation.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ Fig. 8: five cases (nested)
TCOL = G["TCOL"]; CARD_INFL, CARD_DAMG = G["CARD_INFL"], G["CARD_DAMG"]


def figure8():
    from PIL import Image as PILImage
    fig = plt.figure(figsize=(7.2, 10.4))
    g = fig.add_gridspec(3, 4, hspace=0.30, wspace=0.60, left=0.015, right=0.985, top=0.98, bottom=0.03)
    outer = [g[0, 0:2], g[0, 2:4], g[1, 0:2], g[1, 2:4], g[2, 1:3]]
    for tag, spec in zip("abcde", outer):
        rec = CASES[tag]; s = rec["surgery"]
        title = f"{'MRE' if rec['modality'] == 'mr' else 'CTE'}, {s['tertile'].lower()} predicted risk"
        inner = spec.subgridspec(3, 2, height_ratios=[0.22, 0.95, 0.83], width_ratios=[0.88, 1.05], hspace=0.55,
                                 wspace=1.05)
        hax = fig.add_subplot(inner[0, :]); hax.axis("off"); hax.set_xlim(0, 1); hax.set_ylim(0, 1)
        hax.text(-0.02, 1.02, tag, fontsize=11, weight="bold", ha="right", va="top")
        hax.text(0.01, 1.0, title, fontsize=7.8, fontweight="bold", va="top")
        hax.text(0.01, 0.28, f"{s['tertile']} RISK  ·  predicted 5-year surgery risk {s['risk_5y'] * 100:.0f}%",
                 fontsize=6.2, fontweight="bold", color="white", va="center",
                 bbox=dict(boxstyle="round,pad=0.32", fc=TCOL[s["tertile"]], ec="none"))
        d = os.path.join(SCR, "assets", "patients", rec["accession"])
        pngs = sorted(f for f in os.listdir(d) if f.endswith(".png"))
        img = np.array(PILImage.open(os.path.join(d, pngs[len(pngs) // 2])).convert("L"))
        if rec["modality"] == "mr":
            img = np.flipud(img)                      # display-only orientation fix, as in the figure of record
        iax = fig.add_subplot(inner[1:, 0]); iax.imshow(img, cmap="gray"); iax.axis("off")
        accent = BLUE if rec["modality"] == "mr" else AMBER
        infl = [k for k in CARD_INFL if not (rec["modality"] == "ct" and k == "ileum_dwi")]
        card_bars(fig.add_subplot(inner[1, 1]), rec["probs_nested"], infl, "Inflammation", TEAL)
        card_bars(fig.add_subplot(inner[2, 1]), rec["probs_nested"], CARD_DAMG, "Structural damage", accent)
    fig.savefig(f"{OUT}/Fig8_patients.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ supplementary figures
def supplementary():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(wspace=0.30, bottom=0.32))
    for ax, o in zip(axes, ("steroid", "biologic")):
        p = km_panel(ax, km_csv(o), OUTLABEL[o])
        assert (p < 1e-3) == (A43[o]["p"] < 1e-3)
    fig.savefig(f"{OUT}/FigS_km_secondary.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    terms = A23["hazard_ratios"]["combined9"]["surgery"]["terms"]
    feats = list(terms)
    M = np.array([[A23["hazard_ratios"]["combined9"][o]["terms"][f]["coef"] for o in OUTS] for f in feats])
    lim = np.abs(M).max()
    nimg = sum(1 for f in feats if f.startswith("pred_"))
    fig, ax = plt.subplots(figsize=(4.4, 6.0))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels([OUTLABEL[o] for o in OUTS], fontsize=7, rotation=20, ha="right")
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([PRETTY[f[5:]] if f.startswith("pred_") else CLIN_PRETTY.get(f[9:], f[9:]) for f in feats],
                       fontsize=6.4)
    ax.axhline(nimg - .5, color=INK, lw=1.3)
    for i in range(len(feats)):
        for j in range(3):
            ax.text(j, i, f"{np.exp(M[i, j]):.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if abs(M[i, j]) > lim * .55 else INK)
    ax.set_title("Standardized Cox coefficients (cells: HR per 1 SD)", loc="left", fontsize=7.6)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6)
    fig.savefig(f"{OUT}/FigS_feature_pathways.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    th = FI["config"]["thresholds"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.34))
    for ax, h in zip(axes, ("1y", "3y", "5y")):
        c = FI["stage2"]["surgery"]["dca"][h]
        ax.plot(th, c["combined9"], "-", color=GREEN, lw=1.5, label="Combined model")
        ax.plot(th, c["clinical"], "-", color=BLUE, lw=1.1, label="Clinical only")
        ax.plot(th, c["treat_all"], "--", color=GREY, lw=1.1, label="Treat all")
        ax.axhline(0, color=RED, ls=":", lw=1.0, label="Treat none")
        ax.set_title(f"{h[0]}-year horizon (incidence {c['km_incidence'] * 100:.1f}%)", loc="left", fontsize=7.4)
        ax.set_xlabel("Threshold probability", fontsize=7); ax.set_xlim(0, 0.5)
        ax.set_ylim(-0.05, max(max(c["combined9"]), 0.02) * 1.4); spines(ax)
    axes[0].set_ylabel("Net benefit", fontsize=7); axes[0].legend(fontsize=5.8, frameon=False)
    fig.savefig(f"{OUT}/FigS_dca_horizons.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    for m, fname in (("mr", "FigS_roc_mr"), ("ct", "FigS_roc_ct")):
        R = FX["roc"][m]
        keys = [l for l in G["LABELS"] if l in R]
        fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.3), gridspec_kw=dict(wspace=0.32, hspace=0.62))
        for ax in axes.ravel()[len(keys):]:
            ax.axis("off")
        for ax, l in zip(axes.ravel(), keys):
            r = R[l]
            assert abs(r["auc"] - PROD["per_seed"]["42"]["detection"]["CD"][m]["per_label"][l]["auc"]) < 1e-12
            ax.plot(r["fpr"], r["tpr"], color=TEAL, lw=1.3); ax.plot([0, 1], [0, 1], ":", color=MUTED, lw=.8)
            ax.set_xlim(-.02, 1.02); ax.set_ylim(-.02, 1.02); ax.set_aspect("equal")
            ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1]); ax.tick_params(labelsize=5.6, length=2)
            ax.set_title(f"{PRETTY[l]}\nAUC {r['auc']:.3f} (n+ = {r['n_pos']})", fontsize=6.2, loc="left")
            spines(ax)
        for ax in axes[1]:
            ax.set_xlabel("1 − specificity", fontsize=6)
        for ax in axes[:, 0]:
            ax.set_ylabel("Sensitivity", fontsize=6)
        fig.savefig(f"{OUT}/{fname}.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ Fig. 3c, Figs. S6/S7: attention, production seed 42
def attention():
    """Same cases and panel code as the submitted version, maps from export_attention_r1.py (job 20184)."""
    d = os.path.join(SCR, "fig_r1", "attention_r1")
    meta = json.load(open(os.path.join(d, "meta.json")))
    assert len(meta) == 19 and all(m["label"] == 1 for m in meta.values())
    assert max(abs(m["prob"] - m["prob_stored"]) for m in meta.values()) < 1e-5
    G["NPZ_DIR"] = d
    G["figure3c"](); G["figureS_attention"]()
    summ = sorted(({k: m[k] for k in ("modality", "finding", "prob", "prob_stored", "s_star", "mil_attention_max")}
                   for m in meta.values()), key=lambda m: (m["modality"], m["finding"]))
    json.dump({"source": "revision_extra/export_attention_r1.py, job 20184, prod seed_42; accessions removed",
               "cases": summ}, open(os.path.join(SJ, "attention_r1_summary.json"), "w"), indent=1)


# ------------------------------------------------------------------ Fig. 2: framework (R1 design)
def figure2():
    """Layout of record; content as R1: LoRA 9.4% trainable (17.8 of 189.1 million, Supplementary Table S4), MRE bowel
    localization (nnU-Net), Stage 1 images only, nine shared findings into Stage 2, Cox primary, TabFM/RSF secondary."""
    box, arrow, clean = G["box"], G["arrow"], G["clean"]
    from matplotlib.patches import Rectangle, FancyBboxPatch
    assert round(100 * 17.8 / 189.1, 1) == 9.4
    assert sum(1 for k in NS["surgery"] if k == "combined9") == 1
    fig, ax = plt.subplots(figsize=(8.6, 3.3)); clean(ax)
    ax.text(.5, 1.02, "Routine enterography  →  automated phenotyping  →  individualized prognosis",
            ha="center", fontsize=8.6, weight="bold", color=INK)
    ax.add_patch(Rectangle((.225, .05), .40, .80, fc="#F7F9FA", ec=LIGHT, lw=.8, zorder=0))
    ax.text(.425, .875, "Stage 1  ·  detection (images only)", ha="center", fontsize=7.2, weight="bold", color=TEAL)
    ax.add_patch(Rectangle((.645, .05), .355, .80, fc="#FBF7EF", ec=LIGHT, lw=.8, zorder=0))
    ax.text(.8225, .875, "Stage 2  ·  prognosis", ha="center", fontsize=7.2, weight="bold", color=AMBER)

    box(ax, .005, .53, .20, .22, "MR enterography\nnnU-Net bowel localization\nT2 + post-contrast T1\n16 coronal slices per sequence",
        fc="#EDF2F8", ec=BLUE, fs=6.0)
    box(ax, .005, .17, .20, .22, "CT enterography\nTotalSegmentator bowel\nlocalization, contrast-enhanced\n16 axial slices",
        fc="#EDF2F8", ec=BLUE, fs=6.0)
    arrow(ax, .205, .64, .235, .55); arrow(ax, .205, .28, .235, .40)

    box(ax, .235, .42, .16, .16, "frozen DINOv3-B\n+ LoRA (9.4% trainable)", fc="white", ec=TEAL, fs=6.3)
    box(ax, .235, .20, .16, .15, "modality token\n+ FiLM", fc="white", ec=TEAL, fs=6.5)
    arrow(ax, .315, .42, .315, .355)
    box(ax, .415, .22, .19, .40,
        "10 finding-specific\ngated-attention\nMIL heads\n\n16 slices → 1 bag\n\nfistula · stenosis\nwall thickening\ninflammation · …",
        fc="white", ec=TEAL, fs=6.4)
    arrow(ax, .395, .50, .415, .46)
    arrow(ax, .605, .42, .650, .44)
    box(ax, .652, .28, .098, .34, "9 imaging\nbiomarkers\nshared by\nMRE and CTE\n+\n13 clinical\nvariables",
        fc="white", ec=AMBER, fs=5.9)
    ax.text(.701, .245, "restricted diffusion\n(MRE only) not used", ha="center", va="top", fontsize=4.9, color=MUTED)
    arrow(ax, .750, .53, .772, .63)
    box(ax, .772, .555, .102, .21, "elastic-net Cox\nsurvival model\n(primary)", fc="white", ec=AMBER, fs=6.0)
    arrow(ax, .874, .66, .894, .66)
    box(ax, .894, .52, .102, .26,
        "individualized\nevent-free curves\n+ hazard ratios\nsurgery · steroid ·\nbiologic switch",
        fc="white", ec=RED, fs=5.5)
    ax.add_patch(FancyBboxPatch((.772, .10), .224, .17, boxstyle="round,pad=0.006,rounding_size=0.02",
                                fc="white", ec=GREY, lw=1.0, ls=(0, (3, 2)), zorder=2, clip_on=False))
    ax.text(.884, .185, "secondary nonlinear models\nTabFM · random survival forest\n(ranking only)", ha="center",
            va="center", fontsize=5.7, color=MUTED, zorder=3, linespacing=1.35)
    ax.annotate("", xy=(.772, .20), xytext=(.750, .33), zorder=1,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=8, color=GREY, lw=1.0, ls=(0, (3, 2)),
                                shrinkA=1, shrinkB=1))
    fig.savefig(f"{OUT}/Fig2_pipeline.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. S10: fully nested design (as run)
def figureS10():
    """The design run in nested_full/ (stage2_common.nested_designs): per outer fold k, the outer model (trained
    without k) gives the Stage-2 evaluation features of fold k; inner model (k, j), trained without k and j, gives the
    Stage-2 training features of fold j. Drawn for k = 1."""
    from matplotlib.patches import FancyBboxPatch
    C = {"train": ("#DCE8F7", BLUE, "Train"), "test": ("#F8DDDB", RED, "Predict"), "inner": ("#FBEBCB", "#B07A10", "Predict"),
         "unused": ("#EEF0F2", GREY, "not used"), "fit": ("#DDF1E6", GREEN, "Fit Cox"), "score": ("#F8DDDB", RED, "Score once")}
    fig, ax = plt.subplots(figsize=(7.4, 5.0)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    xs = [.25 + i * .118 for i in range(5)]; w, h = .108, .045

    def cell(x, y, kind):
        fc, ec, txt = C[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.008", fc=fc, ec=ec, lw=.9,
                                    ls="-" if kind != "unused" else (0, (2, 2))))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.2, color=ec)

    ax.text(.5, .985, "Fully nested end-to-end validation (outer fold k = 1 shown; repeated for k = 1, …, 5)",
            ha="center", va="top", fontsize=8.2, weight="bold", color=INK)
    ax.text(.02, .915, "Stage 1  ·  25 detector trainings (5 outer + 20 inner), each with early stopping on 10% of its "
            "training patients", fontsize=7, weight="bold", color=TEAL)
    for i, x in enumerate(xs):
        ax.text(x + w / 2, .865, f"Fold {i + 1}", ha="center", fontsize=6.6, color=INK)
    ax.text(.855, .865, "Output", ha="left", fontsize=6.6, color=INK)
    rows = [("Outer model 1", ["test", "train", "train", "train", "train"], "evaluation features\nof fold 1")]
    for j in range(2, 6):
        r = ["unused"] + ["inner" if f == j else "train" for f in range(2, 6)]
        rows.append((f"Inner model (1, {j})", r, f"training features\nof fold {j}"))
    for ri, (lab, kinds, outp) in enumerate(rows):
        y = .80 - ri * .072 - (.02 if ri else 0)
        ax.text(.02, y + h / 2, lab, va="center", fontsize=6.6, color=INK)
        for x, k in zip(xs, kinds):
            cell(x, y, k)
        ax.text(.855, y + h / 2, outp, va="center", fontsize=5.8, color=RED if ri == 0 else "#B07A10", linespacing=1.1)
    ax.annotate("", xy=(.5, .40), xytext=(.5, .47),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=9, color=GREY, lw=1.1))
    ax.text(.52, .435, "finding probabilities (nine shared findings) + 13 clinical variables", fontsize=6.2, color=MUTED,
            va="center")
    ax.text(.02, .365, "Stage 2  ·  elastic-net Cox for outer fold 1", fontsize=7, weight="bold", color=GREEN)
    y = .295
    ax.text(.02, y + h / 2, "Cox model 1", va="center", fontsize=6.6, color=INK)
    for x, k in zip(xs, ["score", "fit", "fit", "fit", "fit"]):
        cell(x, y, k)
    ax.text(.855, y + h / 2, "out-of-fold risk\nof fold 1", va="center", fontsize=5.8, color=RED, linespacing=1.1)
    ax.text(.25, .245, "Fit on folds 2-5 with the inner features (standardization and penalty from these rows only); "
            "applied once to fold 1 with the outer features.", fontsize=5.8, color=MUTED, va="top")
    ax.add_patch(FancyBboxPatch((.12, .085), .80, .08, boxstyle="round,pad=0.004,rounding_size=0.01", fc="#F2F8F4",
                                ec=GREEN, lw=1.0))
    ax.text(.52, .125, "Pool the out-of-fold risks of folds 1-5  →  Harrell C-index, patient-clustered bootstrap 95% CI",
            ha="center", va="center", fontsize=6.2, color=GREEN, weight="bold")
    ax.text(.02, .03, "Fold 1 is never used to train, stop or select any model whose output is evaluated on fold 1; "
            "folds are patient-level.", fontsize=6.0, color=INK)
    fig.savefig(f"{OUT}/FigS10_nested_design.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. S9: MRE input, larger labels (R4.m7)
def figureS9():
    """Same held-out examination and slices as paper/npjdm/make_figS9.py (main checkout, figS9_src, not committed:
    patient images); only the layout changes: tighter grid at full text width and 10-pt sequence labels."""
    import glob
    from PIL import Image
    src = os.path.join(MAIN, "paper", "npjdm", "figS9_src")
    rows = [("T2", sorted(glob.glob(f"{src}/t2/slice_*.png"))), ("T1 + contrast", sorted(glob.glob(f"{src}/t1/slice_*.png")))]
    fig, axes = plt.subplots(4, 8, figsize=(6.5, 3.9),
                             gridspec_kw=dict(wspace=0.02, hspace=0.03, left=0.07, right=0.999, top=0.999, bottom=0.001))
    for r, (name, files) in enumerate(rows):
        assert len(files) == 16, (name, len(files))
        for k, f in enumerate(files):
            ax = axes[2 * r + k // 8, k % 8]
            ax.imshow(np.flipud(np.asarray(Image.open(f).convert("L"))), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0.04, 0.96, str(k + 1), transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color="white")
    fig.canvas.draw()
    for r, (name, _) in enumerate(rows):                 # one label per sequence, centred on its two rows
        top, bot = axes[2 * r, 0].get_position(), axes[2 * r + 1, 0].get_position()
        fig.text(0.035, (top.y1 + bot.y0) / 2, name, rotation=90, ha="center", va="center", fontsize=10,
                 fontweight="bold", color=INK)
    fig.savefig(f"{OUT}/FigS9_mre_input.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


for fn in (figure2, figureS9, figureS10, figure3, figure5, figure6, figure7, figure8, supplementary, attention):
    fn(); print("done", fn.__name__)
print(sorted(os.listdir(OUT)))
