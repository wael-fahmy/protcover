"""Figures of the ISMB version of the paper, written to paper/ismb/figures/.

Every result figure reads only stored result files (results/<tag>/*.csv); nothing is re-run here.
The RECOMB figures (scripts/make_figures.py, figures/) are not touched.

  fig1_overview    what the method does: a prediction set, uneven families (benchmark counts),
                   who sets the threshold (benchmark counts), a threshold that moves with the
                   density ratio (schematic)
  fig2_families    exchangeable split (S1): pathogenic coverage of the same sets counted per variant
                   and per family, for variant-level and family-level calibration
  fig3_shift       lower of the two class coverages against the kind of split, per predictor
  fig4_summary     under-coverage of each method in each evaluation (the numbers of the former
                   summary table, taken from the same functions)
  fig5_ablations   (needs results/ismb/cells_ismb_ablate.csv) under-coverage of the default method
                   with other descriptors, clipping levels and ratio estimators, per predictor

Every word printed inside a figure is set in one block near the top (WORDS, NAME, PRED_LABEL), so a
figure can be reworded without touching the drawing code. Panels (a) and (d) of Fig. 1 are drawings,
not plots of results; their content is set in the same block.
Sizes are the template's: one column is 3.52 in, the full width 7.28 in; text in figures is 7 pt.
Colors and markers per method are those of scripts/make_figures.py.

Usage: python scripts/ismb_figures.py [--only fig1 fig2 ...]
"""
import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from protcover.config import ROOT, load_config, processed_dir, results_dir

sys.path.insert(0, str(ROOT / "scripts"))
from make_tables import SHIFTED, shortfall  # noqa: E402  (same numbers as the tables)

OUT = ROOT / "paper" / "ismb" / "figures"
COL, WIDE = 3.52, 7.28
PRED_ORDER = ["ESM1b", "EVE", "GEMME", "TranceptEVE_L", "PoET"]
PRED_LABEL = {"ESM1b": "ESM-1b", "EVE": "EVE", "GEMME": "GEMME", "TranceptEVE_L": "TranceptEVE", "PoET": "PoET"}
# Same assignment as make_figures.py; C_supp (ProtCOVER-D) takes the next slot of that palette.
COLOR = {"B1_split": "#6250d6", "B3_pool": "#eda100", "B4_gwcp": "#1baf7a", "P_w": "#008300", "C_supp": "#eb6834",
         "C_ratio": "#2a78d6"}
MARKER = {"B1_split": "v", "B3_pool": "s", "B4_gwcp": "D", "P_w": "^", "C_supp": "P", "C_ratio": "o"}
NAME = {"B1_split": "Variant-level", "B3_pool": "Family-level", "B4_gwcp": "Group-weighted", "P_w": "ProtCOVER-W",
        "C_supp": "ProtCOVER-D", "C_ratio": "ProtCOVER"}
INK, MUTED, GRID, PALE = "#0b0b0b", "#52514e", "#d9d8d4", "#f1f0ec"

# ======================================================================================================
# WORDS IN THE FIGURES. Every word printed inside a figure is set in this block (together with NAME and
# PRED_LABEL above), so the authors can reword a figure, or change what the two drawn panels of Fig. 1
# show, without touching the drawing code. After a change: python scripts/ismb_figures.py --only fig1
# ======================================================================================================
WORDS = {
    # Fig. 1, panel (a): a drawing. One row per example: (left box, set, note under the set).
    "f1a_title": "(a) One score in, one set out",
    "f1a_rows": [("high\nscore", "{pathogenic}", "confident call"),
                 ("low\nscore", "{benign}", "confident call"),
                 ("middle\nscore", "{benign, pathogenic}", "the score cannot tell")],
    "f1a_goal": "Goal: the set holds the true label\nfor 90% of the variants of a new family.",
    # Fig. 1, panel (b): benchmark counts. {n}, {median}, {largest} are filled from the data.
    "f1b_title": "(b) Families are uneven",
    "f1b_x": "Family, largest first",
    "f1b_y": "Labeled variants",
    "f1b_note": "{n:,} families\nmedian {median:.0f} variants\nlargest {largest:,}",
    # Fig. 1, panel (c): benchmark counts.
    "f1c_title": "(c) Who sets the threshold?",
    "f1c_variant": "Variant-level calibration:\neach variant counts once",
    "f1c_family": "Family-level calibration:\neach family counts once",
    "f1c_dark": "weight of the 5% largest families",
    "f1c_light": "weight of all other families",
    # Fig. 1, panel (d): a drawing. The flat line sits at f1d_flat; the other line is
    # f1d_intercept + f1d_slope * ratio. These three numbers are illustration only, not results.
    "f1d_title": "(d) Adjusting for shift (schematic)",
    "f1d_flat_label": "Family-level: one threshold",
    "f1d_line_label": "ProtCOVER: threshold\nmoves with the ratio",
    "f1d_x": "Density ratio of the test family\n(1 = as common as among calibration families)",
    "f1d_y": "Threshold (higher = larger sets)",
    "f1d_flat": 0.52, "f1d_intercept": 0.40, "f1d_slope": 0.12,
    # Fig. 2
    "f2_series": ["Variant-level calibration, counted per variant", "Variant-level calibration, counted per family",
                  "Family-level calibration, counted per family", "ProtCOVER, counted per family"],
    "f2_y": "Pathogenic coverage",
    "f2_target": "target 0.90",
    # Fig. 3: tick labels of the six settings, in order
    "f3_ticks": ["none", "0.5", "1", "2", "orphan", "region"],
    "f3_y": "Lower class coverage",
    "f3_x": "Shift: strength of the descriptor shift (none, 0.5, 1, 2), orphan families, held-out regions",
    # Fig. 4: row labels of the eight evaluations, in order
    "f4_rows": ["No shift (S1)", "Descriptor shift (S2)", "Orphan families (S3)", "Held-out regions (S4)",
                "Accuracy shift (S5)", "Later variants, ESM-1b", "New proteins, ESM-1b", "New proteins, ESM2"],
    "f4_x": "Under-coverage (0 = both classes reach the target)",
    "f4_margin": "0.01 margin",
    # Fig. 5: column labels, block titles, row labels (in the order of ABLATION_ROWS, then the two ProtT5 rows)
    "f5_columns": ["ESM-1b", "EVE", "GEMME", "Trancept\nEVE", "PoET", "Descr.\nshift", "Orphan\nfamilies", "Held-out\nregions"],
    "f5_by_predictor": "by predictor",
    "f5_by_split": "by kind of split",
    "f5_default": "Default: all descriptors",
    "f5_groups": {"seq": "Sequence similarity", "depth": "Alignment depth", "emb": "Embedding distance", "length": "Length"},
    "f5_head_only": "One group only",
    "f5_head_removed": "One group removed",
    "f5_head_estimator": "Other ratio estimator",
    "f5_estimators": {"gbm": "Boosted trees", "ulsif": "Least-squares fitting"},
    "f5_head_second": "Embedding distance from ProtT5",
    "f5_second": {"full": "In the full set", "alone": "Alone"},
}
TARGET = 0.9


def setup():
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "pdf.fonttype": 42, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.35,
        "axes.axisbelow": True, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"wrote {name}")


def target_line(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(TARGET, color=MUTED, linewidth=0.6, linestyle=":", zorder=1)


# ---------------------------------------------------------------- Fig. 1: overview

def family_sizes():
    """Labeled variants per family of the benchmark (default family definition), largest first."""
    cfg = load_config()
    fam = pd.read_parquet(processed_dir(cfg) / "families.parquet")
    var = pd.read_parquet(processed_dir(cfg) / "variants.parquet", columns=["protein_id"])
    n = var.merge(fam[["protein_id", cfg["experiment"]["family_def"]]], on="protein_id")
    return n.groupby(cfg["experiment"]["family_def"]).size().sort_values(ascending=False).to_numpy()


def overview_numbers():
    """The benchmark counts quoted in Fig. 1 (also written to results/ismb/overview_numbers.csv)."""
    sizes = family_sizes()
    top = max(1, int(round(0.05 * len(sizes))))
    out = {"n_families": len(sizes), "n_variants": int(sizes.sum()), "n_top5pct": top,
           "share_variants_top5pct": sizes[:top].sum() / sizes.sum(), "share_families_top5pct": top / len(sizes),
           "median_variants": float(np.median(sizes)), "max_variants": int(sizes.max())}
    return sizes, out


def fig_overview():
    sizes, num = overview_numbers()
    pd.DataFrame([num]).to_csv(results_dir() / "ismb" / "overview_numbers.csv", index=False)
    fig = plt.figure(figsize=(WIDE, 1.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.08, 0.95, 1.0, 1.0], wspace=0.42, left=0.01, right=0.995, top=0.86,
                          bottom=0.2)
    dark, light = COLOR["B1_split"], "#cfc9f3"

    # (a) from a score to a prediction set
    ax = fig.add_subplot(gs[0])
    ax.set_axis_off()
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_title(WORDS["f1a_title"], loc="left", pad=4)
    rows = WORDS["f1a_rows"]
    for i, (score, pset, note) in enumerate(rows):
        y = 0.80 - 0.33 * i
        ax.add_patch(FancyBboxPatch((0.02, y - 0.10), 0.27, 0.20, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc=PALE, ec=MUTED, lw=0.5, clip_on=False))
        ax.text(0.155, y, score, ha="center", va="center", color=INK)
        ax.add_patch(FancyArrowPatch((0.32, y), (0.40, y), arrowstyle="-|>", mutation_scale=6, color=MUTED, lw=0.6))
        ax.add_patch(FancyBboxPatch((0.43, y - 0.10), 0.55, 0.20, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc="white", ec=COLOR["C_ratio"], lw=0.8, clip_on=False))
        ax.text(0.705, y + 0.035, pset, ha="center", va="center", color=INK, fontsize=6.5)
        ax.text(0.705, y - 0.05, note, ha="center", va="center", color=MUTED, fontsize=6)
    ax.text(0.5, -0.13, WORDS["f1a_goal"],
            ha="center", va="top", color=INK, transform=ax.transAxes)

    # (b) uneven families (benchmark counts)
    ax = fig.add_subplot(gs[1])
    rank = np.arange(1, len(sizes) + 1)
    top = num["n_top5pct"]
    ax.fill_between(rank[:top], sizes[:top], 0.8, step="mid", color=dark, lw=0)
    ax.fill_between(rank[top - 1:], sizes[top - 1:], 0.8, step="mid", color=light, lw=0)
    ax.set_yscale("log"), ax.set_xscale("log")
    ax.set_ylim(0.8, sizes.max() * 1.5), ax.set_xlim(1, len(sizes))
    ax.set_xlabel(WORDS["f1b_x"]), ax.set_ylabel(WORDS["f1b_y"])
    ax.set_title(WORDS["f1b_title"], loc="left", pad=4)
    ax.text(0.97, 0.95, WORDS["f1b_note"].format(n=num["n_families"], median=num["median_variants"], largest=num["max_variants"]),
            transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=6)

    # (c) who sets the threshold (benchmark counts)
    ax = fig.add_subplot(gs[2])
    ax.set_axis_off()
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_title(WORDS["f1c_title"], loc="left", pad=4)
    bars = [(WORDS["f1c_variant"], num["share_variants_top5pct"], 0.66),
            (WORDS["f1c_family"], num["share_families_top5pct"], 0.20)]
    for label, share, y in bars:
        ax.text(0.0, y + 0.17, label, ha="left", va="bottom", color=INK)
        ax.add_patch(plt.Rectangle((0.0, y), share, 0.13, fc=dark, ec="none"))
        ax.add_patch(plt.Rectangle((share, y), 1 - share, 0.13, fc=light, ec="none"))
        ax.text(min(share + 0.02, 0.6) if share < 0.2 else share / 2, y + 0.065, f"{100 * share:.0f}%",
                ha="left" if share < 0.2 else "center", va="center", color=INK if share < 0.2 else "white")
    ax.add_patch(plt.Rectangle((0.0, -0.02), 0.06, 0.06, fc=dark, ec="none", clip_on=False))
    ax.text(0.08, 0.01, WORDS["f1c_dark"], va="center", color=INK, fontsize=6)
    ax.add_patch(plt.Rectangle((0.0, -0.12), 0.06, 0.06, fc=light, ec="none", clip_on=False))
    ax.text(0.08, -0.09, WORDS["f1c_light"], va="center", color=INK, fontsize=6)

    # (d) a threshold that moves with the density ratio (schematic)
    ax = fig.add_subplot(gs[3])
    w = np.linspace(0, 3, 50)
    ax.plot(w, np.full_like(w, WORDS["f1d_flat"]), color=COLOR["B3_pool"], ls="--", lw=1.2, label=WORDS["f1d_flat_label"])
    ax.plot(w, WORDS["f1d_intercept"] + WORDS["f1d_slope"] * w, color=COLOR["C_ratio"], lw=1.4, label=WORDS["f1d_line_label"])
    ax.axvline(1.0, color=MUTED, lw=0.5, ls=":")
    ax.set_xlim(0, 3), ax.set_ylim(0.3, 0.95)
    ax.set_xticks([0, 1, 2, 3]), ax.set_yticks([])
    ax.set_xlabel(WORDS["f1d_x"])
    ax.set_ylabel(WORDS["f1d_y"])
    ax.set_title(WORDS["f1d_title"], loc="left", pad=4)
    ax.legend(loc="upper left", frameon=False, handlelength=1.8, borderaxespad=0.2)
    ax.grid(False)
    save(fig, "fig1_overview")


# ---------------------------------------------------------------- Fig. 2: families, no shift

def cell(summ, scenario, beta, method, cc, metric, alpha=0.1):
    m = (summ["scenario"] == scenario) & (summ["method"] == method) & (summ["cc"] == cc) & (summ["metric"] == metric)
    m &= np.isclose(summ["alpha"], alpha)
    m &= summ["beta"].isna() if beta is None else np.isclose(summ["beta"].fillna(-9), beta)
    return summ[m].set_index("predictor").loc[PRED_ORDER]


def fig_families():
    """S1: the same class-conditional sets, pathogenic coverage counted per variant and per family."""
    summ = pd.read_csv(results_dir() / "main" / "summary.csv")
    series = [(m, metric, label, face) for (m, metric, face), label in zip(
        [("B1_split", "cov_path_variant", "white"), ("B1_split", "cov_path_family", None),
         ("B3_pool", "cov_path_family", None), ("C_ratio", "cov_path_family", None)], WORDS["f2_series"])]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    x = np.arange(len(PRED_ORDER))
    for (m, metric, label, face), o in zip(series, np.linspace(-0.27, 0.27, len(series))):
        d = cell(summ, "S1", 0.0, m, True, metric)
        ax.errorbar(x + o, d["mean"], yerr=[d["mean"] - d["ci_lo"], d["ci_hi"] - d["mean"]], fmt=MARKER[m],
                    color=COLOR[m], mfc=face or COLOR[m], mec=COLOR[m], ms=4, elinewidth=0.7, capsize=0, label=label)
    target_line(ax)
    ax.text(-0.46, TARGET - 0.004, WORDS["f2_target"], ha="left", va="top", color=MUTED, fontsize=6)
    ax.set_xticks(x, [PRED_LABEL[p] for p in PRED_ORDER])
    ax.set_ylabel(WORDS["f2_y"])
    ax.set_ylim(0.74, 0.94)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.47, -0.13), ncol=1, frameon=False, handletextpad=0.3,
              labelspacing=0.25)
    save(fig, "fig2_families")


# ---------------------------------------------------------------- Fig. 3: behaviour under shift

SETTINGS = [(s, b, lab) for (s, b), lab in zip([("S1", 0.0), ("S2", 0.5), ("S2", 1.0), ("S2", 2.0), ("S3", None), ("S4", None)],
                                               WORDS["f3_ticks"])]
SHIFT_METHODS = ["B3_pool", "B4_gwcp", "P_w", "C_ratio"]


def worse_class(summ, scenario, beta, method):
    """Lower of the two family-weighted class coverages (seed means) with that class's interval."""
    p = cell(summ, scenario, beta, method, True, "cov_path_family")
    b = cell(summ, scenario, beta, method, True, "cov_benign_family")
    low = p.where(p["mean"] <= b["mean"], b)
    return low[["mean", "ci_lo", "ci_hi"]]


def fig_shift():
    summ = pd.read_csv(results_dir() / "main" / "summary.csv")
    fig, axes = plt.subplots(1, 5, figsize=(WIDE, 1.8), sharey=True)
    dodge = dict(zip(SHIFT_METHODS, (-0.21, -0.07, 0.07, 0.21)))
    rows = []
    for c, pred in enumerate(PRED_ORDER):
        ax = axes[c]
        for m in SHIFT_METHODS:
            vals = pd.DataFrame([worse_class(summ, s, b, m).loc[pred] for s, b, _ in SETTINGS])
            x = np.arange(len(SETTINGS)) + dodge[m]
            ax.errorbar(x[:4], vals["mean"][:4], yerr=[(vals["mean"] - vals["ci_lo"])[:4], (vals["ci_hi"] - vals["mean"])[:4]],
                        color=COLOR[m], marker=MARKER[m], ms=3.2, lw=0.9, elinewidth=0.6, capsize=0, label=NAME[m])
            ax.errorbar(x[4:], vals["mean"][4:], yerr=[(vals["mean"] - vals["ci_lo"])[4:], (vals["ci_hi"] - vals["mean"])[4:]],
                        color=COLOR[m], marker=MARKER[m], ms=3.2, lw=0, elinewidth=0.6, capsize=0)
            rows += [dict(predictor=pred, method=m, scenario=s, beta=b, worse_class=v)
                     for (s, b, _), v in zip(SETTINGS, vals["mean"])]
        target_line(ax)
        ax.axvline(3.5, color=GRID, lw=0.6)
        ax.set_title(PRED_LABEL[pred])
        ax.set_xticks(range(len(SETTINGS)), [lab for _, _, lab in SETTINGS], rotation=35, ha="right", rotation_mode="anchor")
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, len(SETTINGS) - 0.5)
    axes[0].set_ylabel(WORDS["f3_y"])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03), columnspacing=1.6)
    fig.text(0.5, 0.115, WORDS["f3_x"],
             ha="center", va="center", color=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=0.6)
    pd.DataFrame(rows).to_csv(results_dir() / "ismb" / "fig3_values.csv", index=False)
    save(fig, "fig3_shift")


# ---------------------------------------------------------------- Fig. 4: one row per evaluation

SUMMARY_METHODS = ["B3_pool", "B4_gwcp", "P_w", "C_supp", "C_ratio"]


def summary_rows():
    """(label, group, seed-summary table, cells) for each evaluation, as in the former summary table."""
    r = results_dir()
    read = lambda tag: pd.read_csv(r / tag / "seed_summary.csv")
    main = read("main")
    rows = [("Benchmark", main, [("S1", 0.0)]),
            ("Benchmark", main, [("S2", 0.5), ("S2", 1.0), ("S2", 2.0)]),
            ("Benchmark", main, [("S3", None)]),
            ("Benchmark", main, [("S4", None)]),
            ("Benchmark", read("stress_s5"), [("S5", 1.0)]),
            ("External", read("external"), SHIFTED),
            ("External", read("unseen"), [("U", None)]),
            ("External", read("unseen_esm2"), [("U", None)])]
    return [(label, *row) for label, row in zip(WORDS["f4_rows"], rows)]


def fig_summary():
    rows = summary_rows()
    fig, ax = plt.subplots(figsize=(COL, 2.25))
    ys = np.arange(len(rows))[::-1].astype(float)
    off = dict(zip(SUMMARY_METHODS, np.linspace(0.28, -0.28, len(SUMMARY_METHODS))))
    table = []
    for y, (label, group, df, cells) in zip(ys, rows):
        for m in SUMMARY_METHODS:
            gap = shortfall(df, m, cells)[0]
            if len(gap) > 1:
                ax.plot([gap.min(), gap.max()], [y + off[m]] * 2, color=COLOR[m], lw=0.7, alpha=0.6, solid_capstyle="butt")
            ax.plot(gap.mean(), y + off[m], marker=MARKER[m], color=COLOR[m], ms=3.6, lw=0,
                    label=NAME[m] if y == ys[0] else None)
            table.append(dict(evaluation=label, group=group, method=m, gap_mean=gap.mean(), gap_min=gap.min(),
                              gap_max=gap.max(), n_cells=len(gap)))
    for y in ys[:-1]:
        ax.axhline(y - 0.5, color=GRID, lw=0.4)
    ax.axhline(ys[4] - 0.5, color=MUTED, lw=0.6)
    ax.axvline(0, color=MUTED, lw=0.6, ls=":")
    ax.axvline(0.01, color=MUTED, lw=0.5, ls="--")
    ax.text(0.012, len(rows) - 0.45, WORDS["f4_margin"], ha="left", va="top", color=MUTED, fontsize=6)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.004, 0.145)
    ax.set_xlabel(WORDS["f4_x"])
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.36, -0.17), ncol=3, frameon=False, columnspacing=1.2,
              handletextpad=0.2)
    pd.DataFrame(table).to_csv(results_dir() / "ismb" / "fig4_values.csv", index=False)
    save(fig, "fig4_summary")


# ---------------------------------------------------------------- Fig. 5: ablations per predictor

_G, _E = WORDS["f5_groups"], WORDS["f5_estimators"]
ABLATION_ROWS = [  # (row label, method in the result files, heading printed above the row or None)
    (WORDS["f5_default"], "C_ratio", None),
    (_G["seq"], "C_ratio[seq]", WORDS["f5_head_only"]),
    (_G["depth"], "C_ratio[depth]", None),
    (_G["emb"], "C_ratio[emb]", None),
    (_G["seq"], "C_ratio[main-seq]", WORDS["f5_head_removed"]),
    (_G["depth"], "C_ratio[main-depth]", None),
    (_G["emb"], "C_ratio[main-emb]", None),
    (_G["length"], "C_ratio[support]", None),
    (_E["gbm"], "C_ratio[gbm]", WORDS["f5_head_estimator"]),
    (_E["ulsif"], "C_ratio[ulsif]", None),
]


def fig_ablations(source="ablation_summary.csv"):
    """Under-coverage of ProtCOVER when the density ratio is fitted with other descriptors or another
    estimator: mean over the five shifted settings of each predictor (left block) and mean over the
    predictors for each kind of split (right block)."""
    path = results_dir() / "ismb" / source
    if not path.exists():
        print(f"fig5 skipped: {path.name} is absent")
        return
    t = pd.read_csv(path).set_index("method")
    rows = list(ABLATION_ROWS)
    emb = results_dir() / "ismb" / "ablation_summary_ismb_embed.csv"
    if emb.exists():  # second embedding model (ProtT5-XL-U50), run ismb_embed
        e = pd.read_csv(emb).set_index("method")
        t = pd.concat([t, e.loc[[m for m in e.index if m not in t.index]]])
        rows += [(WORDS["f5_second"]["full"], "C_ratio[emb2]", WORDS["f5_head_second"]),
                 (WORDS["f5_second"]["alone"], "C_ratio[emb2only]", None)]
    cols = [f"gap_{p}" for p in PRED_ORDER] + ["gap_split_descriptor", "gap_split_orphan", "gap_split_region"]
    labels = WORDS["f5_columns"]
    n_head = sum(h is not None for _, _, h in rows)
    fig, ax = plt.subplots(figsize=(COL, 0.175 * (len(rows) + n_head) + 0.45))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("gap", ["#ffffff", "#f6c9b6", "#eb6834"])
    vmax = 0.03
    y, yticks, ylabels = 0.0, [], []
    for label, method, head in rows:
        if head is not None:
            ax.text(-0.62, y, head, ha="right", va="center", color=INK, fontweight="bold", transform=ax.transData)
            y += 1
        for x, c in enumerate(cols):
            v = float(t.loc[method, c])
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fc=cmap(min(v / vmax, 1.0)), ec="white", lw=0.8))
            ax.text(x, y, f"{v:.3f}", ha="center", va="center", color=INK, fontsize=5.6,
                    fontweight="bold" if method == "C_ratio" else "normal")
        yticks.append(y), ylabels.append(label)
        y += 1
    ax.axvline(len(PRED_ORDER) - 0.5, color=MUTED, lw=0.6)
    ax.text((len(PRED_ORDER) - 1) / 2, -1.75, WORDS["f5_by_predictor"], ha="center", va="center", color=INK, fontsize=6.2)
    ax.text(len(PRED_ORDER) + 1, -1.75, WORDS["f5_by_split"], ha="center", va="center", color=INK, fontsize=6.2)
    ax.set_xlim(-0.5, len(cols) - 0.5), ax.set_ylim(y - 0.5, -2.2)
    ax.set_xticks(range(len(cols)), labels, fontsize=5.8), ax.set_yticks(yticks, ylabels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(False)
    save(fig, "fig5_ablations" if source == "ablation_summary.csv" else "fig5_smoke")


FIGS = {"fig1": fig_overview, "fig2": fig_families, "fig3": fig_shift, "fig4": fig_summary, "fig5": fig_ablations}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=sorted(FIGS), default=sorted(FIGS))
    args = ap.parse_args()
    setup()
    (results_dir() / "ismb").mkdir(parents=True, exist_ok=True)
    for name in args.only:
        FIGS[name]()


if __name__ == "__main__":
    main()
