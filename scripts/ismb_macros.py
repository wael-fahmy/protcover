"""Macros and small tables for the ISMB version of the paper.

Writes, under paper/ismb/tables/:
  macros.tex         a copy of paper/tables/macros.tex (written by make_tables.py, which this script
                     does not change) with numeric ranges "a--b" written "a to b"
  macros_ismb.tex    numbers of the comparisons added for this version, from results/ismb/*.csv and
                     the stored summaries (set sizes and single-label rates at matched coverage,
                     protein-level calibration, ablations, function-based families)
  newprotein.tex     under-coverage on the proteins outside the benchmark, per method
  supp_protein.tex, supp_ablation_summary.tex, supp_ablation_cells.tex, supp_embedding.tex,
  supp_pfam_sizes.tex, supp_pfam_results.tex
                     tables of the supplement for the comparisons added for this version

Macros of a comparison appear once its result file exists; its supplement table shows a note until then.

Usage: python scripts/ismb_macros.py
"""
import re
import sys

import numpy as np
import pandas as pd

from protcover.config import ROOT, results_dir

sys.path.insert(0, str(ROOT / "scripts"))
from make_tables import SHIFTED, is_shifted, matched_size, shortfall  # noqa: E402

SRC = ROOT / "paper" / "tables" / "macros.tex"
OUT = ROOT / "paper" / "ismb" / "tables"
FAMILY = ["B3_pool", "B4_gwcp", "P_w", "C_supp", "C_ratio"]
NAME = {"B3_pool": "Family-level", "B4_gwcp": "Group-weighted", "P_w": "ProtCOVER-W", "C_supp": "ProtCOVER-D",
        "C_ratio": "ProtCOVER"}
PENDING = r"\textit{[pending]}"
MARGIN = 0.01


def convert(text):
    return re.sub(r"(?<=[0-9%}])--(?=[\\$+\-0-9.])", " to ", text)


def f3(x):
    return f"{x:.3f}"


def span(values, fmt=f3):
    v = np.asarray(values, float)
    return fmt(v.min()) if fmt(v.min()) == fmt(v.max()) else f"{fmt(v.min())} to {fmt(v.max())}"


def matched_rate(df, methods, column, target=0.9):
    """Mean of `column` at pathogenic coverage `target`, interpolated along alpha, over the shifted
    cells where every method reaches the target (the cells of make_tables.matched_size)."""
    s = df[(df["cc"] == True) & is_shifted(df)].assign(beta=lambda d: d["beta"].fillna(-1))  # noqa: E712
    vals = {}
    for m in methods:
        vals[m] = {}
        for cell, g in s[s["method"] == m].groupby(["scenario", "beta", "predictor"]):
            g = g.sort_values("cov_path_family_mean")
            cov, y = g["cov_path_family_mean"].to_numpy(), g[column].to_numpy()
            if len(g) > 1 and cov[0] <= target <= cov[-1]:
                vals[m][cell] = np.interp(target, cov, y)
    common = set.intersection(*(set(v) for v in vals.values()))
    return {m: float(np.mean([vals[m][c] for c in common])) for m in methods}, len(common)


def main_macros(M):
    seed = pd.read_csv(results_dir() / "main" / "seed_summary.csv")
    s = seed[(seed["cc"] == True) & np.isclose(seed["alpha"], 0.1) & is_shifted(seed)]  # noqa: E712
    sizes, n = matched_size(seed, FAMILY)
    for m, tag in [("B3_pool", "Hcp"), ("B4_gwcp", "Gwcp"), ("C_ratio", "Cr")]:
        M[f"sizeAlpha{tag}"] = f3(s[s["method"] == m]["set_size_mean"].mean())  # sizeMatched* come from macros.tex
    M["sizeAlphaPw"] = f3(s[s["method"] == "P_w"]["set_size_mean"].mean())
    # Strongest descriptor shift: where ProtCOVER's differences from group weighting exceed the margin.
    cc = seed[(seed["cc"] == True) & np.isclose(seed["alpha"], 0.1)]  # noqa: E712
    strong = cc[(cc["scenario"] == "S2") & np.isclose(cc["beta"].fillna(-1), 2.0)]
    low = lambda d: d[["cov_path_family_mean", "cov_benign_family_mean"]].min(axis=1)
    cr, gw = strong[strong["method"] == "C_ratio"], strong[strong["method"] == "B4_gwcp"]
    M["strongCrLowRange"] = span(low(cr))
    M["strongCrSizeRange"] = span(cr["set_size_mean"], lambda x: f"{x:.2f}")
    M["strongGwcpSizeRange"] = span(gw["set_size_mean"], lambda x: f"{x:.2f}")
    # Spread between families without shift: families with at least ten variants whose coverage is below 0.85.
    s1 = cc[(cc["scenario"] == "S1") & (cc["method"] == "B3_pool")]
    M["dispBelowHcpRange"] = span(s1["frac_fam_below_mean"], lambda x: f"{100 * x:.0f}\\%")
    M["dispBelowNull"] = f"{100 * s1['null_frac_fam_below_mean'].mean():.0f}\\%"
    M["emptyRateMax"] = f"{100 * cc['empty_rate_mean'].max():.1f}\\%"
    single, n1 = matched_rate(seed, FAMILY, "singleton_rate_mean")
    err, _ = matched_rate(seed, FAMILY, "ret_singleton_error_mean")  # error among the single-label sets
    M["matchedSingleRange"] = span(list(single.values()), lambda x: f"{100 * x:.0f}\\%")
    M["matchedSingleErrRange"] = span(list(err.values()))
    M["matchedNCells"] = str(n1)
    pd.DataFrame({"method": FAMILY, "set_size": [sizes[m] for m in FAMILY], "single_label_rate": [single[m] for m in FAMILY],
                  "single_label_error": [err[m] for m in FAMILY], "n_cells": n1}).to_csv(
        results_dir() / "ismb" / "matched_coverage.csv", index=False)


def overview_macros(M):
    p = results_dir() / "ismb" / "overview_numbers.csv"
    if not p.exists():
        M["topFamShareVar"] = PENDING
        return
    M["topFamShareVar"] = f"{100 * pd.read_csv(p)['share_variants_top5pct'].iloc[0]:.0f}\\%"


def protein_macros(M):
    r = results_dir() / "ismb"
    if not (r / "cells_ismb_protein.csv").exists():
        for k in ["protDiffRange", "protWithin", "protCells", "protLargest", "protGapCr", "protGapCrProt", "protGapHcp",
                  "protGapHcpProt", "protSizeRange"]:
            M[k] = PENDING
        return
    # Lower class coverage on the seed-averaged coverages, as for every other number of the paper.
    c = pd.read_csv(r / "cells_ismb_protein.csv")
    c = c[c["population"] == "all"]
    assert (c["n_seeds"] == 10).all(), "protein-level run: fewer than ten seeds"
    c = c.assign(low=c[["cov_path", "cov_benign"]].min(axis=1))
    keys = ["scenario", "beta", "predictor"]
    rows = []
    for base in ("B3_pool", "P_w", "C_ratio"):
        f = c[c["method"] == base].set_index(keys)
        q = c[c["method"] == f"{base}[protein]"].set_index(keys)
        rows.append(pd.DataFrame({"method": base, "diff_low": q["low"] - f["low"], "diff_size": q["set_size"] - f["set_size"]}).reset_index())
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(r / "protein_level_cells.csv", index=False)
    by = d.groupby(["method", "scenario", "beta"])["diff_low"].mean()  # mean over predictors, protein minus family
    M["protDiffRange"] = f"{max(-by.max(), 0):.3f} to {-by.min():.3f}"  # how much lower the protein unit is
    M["protDiffHigherCases"] = str(int((by > 0).sum()))
    M["protWithin"] = str(int((d["diff_low"].abs() < MARGIN).sum()))
    M["protCells"] = str(len(d))
    M["protLargest"] = f3(d["diff_low"].abs().max())
    outside = d[d["diff_low"].abs() >= MARGIN]
    M["protOutside"] = str(len(outside))
    M["protOutsideHcp"] = str(int((outside["method"] == "B3_pool").sum()))
    M["protOutsideEsm"] = str(int((outside["predictor"] == "ESM1b").sum()))
    M["protSizeRange"] = span(-d.groupby(["method", "scenario", "beta"])["diff_size"].mean())
    sh = c[c["scenario"] != "S1"]
    gap = sh.groupby("method")["gap"].mean()
    M["protGapCr"], M["protGapCrProt"] = f3(gap["C_ratio"]), f3(gap["C_ratio[protein]"])
    M["protGapHcp"], M["protGapHcpProt"] = f3(gap["B3_pool"]), f3(gap["B3_pool[protein]"])


def ablation_macros(M):
    p = results_dir() / "ismb" / "ablation_summary.csv"
    if not p.exists():
        return
    t = pd.read_csv(p).set_index("method")
    for key, tag in [("C_ratio", "Default"), ("C_ratio[seq]", "SeqOnly"), ("C_ratio[depth]", "DepthOnly"),
                     ("C_ratio[emb]", "EmbOnly"), ("C_ratio[support]", "NoLength"), ("C_ratio[main-seq]", "NoSeq"),
                     ("C_ratio[main-depth]", "NoDepth"), ("C_ratio[main-emb]", "NoEmb"),
                     ("C_ratio[main+scores]", "Scores"), ("C_ratio[gbm]", "Gbm"), ("C_ratio[ulsif]", "Ulsif"),
                     ("C_ratio[clip5]", "ClipFive"), ("C_ratio[clip100]", "ClipHundred"), ("C_ratio[noclip]", "NoClip"),
                     ("P_w", "Pw"), ("P_w[gbm]", "PwGbm"), ("P_w[ulsif]", "PwUlsif")]:
        if key in t.index:
            M[f"ablGap{tag}"] = f3(t.loc[key, "gap_mean"])
            M[f"ablDescr{tag}"] = f3(t.loc[key, "gap_split_descriptor"])
            M[f"ablOrphan{tag}"] = f3(t.loc[key, "gap_split_orphan"])
            M[f"ablRegion{tag}"] = f3(t.loc[key, "gap_split_region"])
            M[f"ablMax{tag}"] = f3(t.loc[key, "gap_max"])
            M[f"ablWorse{tag}"] = str(int(t.loc[key, "n_worse_than_default"]))
            M[f"ablSize{tag}"] = f"{t.loc[key, 'set_size_mean']:.2f}"
    M["ablNCells"] = str(int(t["n_cells"].iloc[0]))


def embedding_macros(M):
    """Second embedding model (ProtT5-XL-U50): its distance in place of the first model's in the full
    descriptor set, and the embedding distance alone for each model (run ismb_embed)."""
    r = results_dir() / "ismb"
    if not (r / "ablation_summary_ismb_embed.csv").exists():
        return
    t = pd.read_csv(r / "ablation_summary_ismb_embed.csv").set_index("method")
    for key, tag in [("C_ratio", "Default"), ("C_ratio[emb2]", "Full"), ("C_ratio[emb2only]", "Alone"),
                     ("C_ratio[emb]", "AloneFirst"), ("C_supp", "Cs"), ("C_supp[emb2]", "CsFull")]:
        M[f"embGap{tag}"] = f3(t.loc[key, "gap_mean"])
        M[f"embMax{tag}"] = f3(t.loc[key, "gap_max"])
        M[f"embSize{tag}"] = f"{t.loc[key, 'set_size_mean']:.2f}"
    c = pd.read_csv(r / "cells_ismb_embed.csv")
    c = c[(c["population"] == "all") & (c["scenario"] != "S1")].set_index(["scenario", "beta", "predictor"])
    for a, b, tag in [("C_ratio[emb2]", "C_ratio", "Full"), ("C_ratio[emb2only]", "C_ratio[emb]", "Alone"),
                      ("C_supp[emb2]", "C_supp", "CsFull")]:
        d = c[c["method"] == a]["gap"] - c[c["method"] == b]["gap"]
        M[f"embBetter{tag}"] = str(int((d < -MARGIN).sum()))  # second model smaller by more than the margin
        M[f"embWorse{tag}"] = str(int((d > MARGIN).sum()))
    M["embNCells"] = str(int(t["n_cells"].iloc[0]))


def supp_embedding(path):
    r = results_dir() / "ismb"
    if not (r / "ablation_summary_ismb_embed.csv").exists():
        return empty_table(path, "second embedding model")
    t = pd.read_csv(r / "ablation_summary_ismb_embed.csv").set_index("method")
    names = [("C_ratio", "ProtCOVER (default, ESM2 distance)"), ("C_ratio[emb2]", "ProtCOVER, ProtT5 distance in the full set"),
             ("C_ratio[emb]", "ProtCOVER, ESM2 distance alone"), ("C_ratio[emb2only]", "ProtCOVER, ProtT5 distance alone"),
             ("C_supp", "ProtCOVER-D (ESM2 distance)"), ("C_supp[emb2]", "ProtCOVER-D, ProtT5 distance")]
    kinds = [("gap_split_descriptor", "Descr."), ("gap_split_orphan", "Orphan"), ("gap_split_region", "Region")]
    lines = [r"\begin{tabular}{l" + "c" * (len(PRED) + len(kinds) + 4) + "}", r"\toprule",
             r" & \multicolumn{" + str(len(PRED)) + r"}{c}{Per predictor} & \multicolumn{" + str(len(kinds)) + r"}{c}{Per kind of split} & & & & \\",
             rf"\cmidrule(lr){{2-{len(PRED) + 1}}}\cmidrule(lr){{{len(PRED) + 2}-{len(PRED) + len(kinds) + 1}}}",
             "Variant & " + " & ".join(PRED_LABEL[q] for q in PRED) + " & " + " & ".join(n for _, n in kinds)
             + r" & Mean & Max. & No shift & Set size \\", r"\midrule"]
    for m, name in names:
        row = t.loc[m]
        cells = [f3(row[f"gap_{q}"]) for q in PRED] + [f3(row[k]) for k, _ in kinds] + [f3(row["gap_mean"]), f3(row["gap_max"]),
                                                                                     f3(row["gap_no_shift"]), f"{row['set_size_mean']:.3f}"]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(path, lines)


def pfam_macros(M):
    """Sizes of the function-based definitions and, once a sensitivity run has been summarized
    (summarize.py --tag sens_pfam_arch --skip-support), its under-coverage over the shifted cells."""
    r = results_dir()
    if not (r / "ismb" / "pfam_families.csv").exists():
        return
    t = pd.read_csv(r / "ismb" / "pfam_families.csv").set_index("definition")
    for key, tag in [("fam_pfam_arch", "Arch"), ("fam_pfam_any", "Any")]:
        M[f"pfam{tag}NFam"] = f"{int(t.loc[key, 'n_families']):,}"
        M[f"pfam{tag}Largest"] = f"{int(t.loc[key, 'max_family_size']):,}"
        M[f"pfam{tag}LargestShare"] = f"{100 * t.loc[key, 'share_largest']:.1f}" + "\\%"
        q = r / f"sens_pfam_{tag.lower()}" / "seed_summary.csv"
        if not q.exists():
            continue
        df = pd.read_csv(q)
        for m, name in [("B3_pool", "Hcp"), ("B4_gwcp", "Gwcp"), ("P_w", "Pw"), ("C_supp", "Cs"), ("C_ratio", "Cr")]:
            v = shortfall(df, m, SHIFTED)[0]
            M[f"pfam{tag}Short{name}"] = f3(v.mean())
            M[f"pfam{tag}Max{name}"] = f3(v.max())
        cc = df[(df["cc"] == True) & np.isclose(df["alpha"], 0.1)]  # noqa: E712
        # without shift: pathogenic coverage per family, range over predictors
        for m, name in [("B1_split", "Split"), ("B3_pool", "Hcp"), ("C_ratio", "Cr")]:
            M[f"pfam{tag}{name}Path"] = span(cc[(cc["scenario"] == "S1") & (cc["method"] == m)]["cov_path_family_mean"])
        # shifted cells: mean set size, and cells where ProtCOVER differs from a baseline by more than the margin
        sh = cc[is_shifted(cc)]
        for m, name in [("B3_pool", "Hcp"), ("B4_gwcp", "Gwcp"), ("C_supp", "Cs"), ("C_ratio", "Cr")]:
            M[f"pfam{tag}Size{name}"] = f3(sh[sh["method"] == m]["set_size_mean"].mean())
        cr = shortfall(df, "C_ratio", SHIFTED)[0]
        for m, name in [("B3_pool", "Hcp"), ("B4_gwcp", "Gwcp"), ("C_supp", "Cs")]:
            d = cr - shortfall(df, m, SHIFTED)[0].reindex(cr.index)
            M[f"pfam{tag}CrBetter{name}"] = str(int((d < -MARGIN).sum()))
            M[f"pfam{tag}CrWorse{name}"] = str(int((d > MARGIN).sum()))
        M[f"pfam{tag}NCells"] = str(len(cr))
        # largest share of test families with an infinite threshold (both labels) in any shifted cell
        for m, name in [("C_supp", "Cs"), ("C_ratio", "Cr")]:
            M[f"pfam{tag}Abstain{name}"] = f"{100 * sh[sh['method'] == m]['abstain_rate_family_mean'].max():.1f}" + "\\%"
        sp = pd.read_csv(r / f"sens_pfam_{tag.lower()}" / "splits.csv")
        M[f"pfam{tag}NTestFam"] = f"{int(round(sp['n_test_fam'].mean())):,}"
        M[f"pfam{tag}NCalConfFam"] = f"{int(round(sp['n_cal_conf_fam'].mean())):,}"


def table_newprotein(path):
    un = {t: pd.read_csv(results_dir() / t / "seed_summary.csv") for t in ("unseen", "unseen_esm2")}
    cols = [("unseen", "U"), ("unseen", "Ustrict"), ("unseen_esm2", "U"), ("unseen_esm2", "Ustrict")]
    lines = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{ESM-1b} & \multicolumn{2}{c}{ESM2} \\", r"\cmidrule{2-3}\cmidrule{4-5}",
             r"Method & All & No homolog & All & No homolog \\", r"\midrule"]
    rows = []
    for m in FAMILY:
        vals = [float(shortfall(un[t], m, [(pop, None)])[0].iloc[0]) for t, pop in cols]
        rows.append((m, vals))
        lines.append(NAME[m] + " & " + " & ".join(f3(v) for v in vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    pd.DataFrame([dict(method=m, esm1b_all=v[0], esm1b_no_homolog=v[1], esm2_all=v[2], esm2_no_homolog=v[3])
                  for m, v in rows]).to_csv(results_dir() / "ismb" / "newprotein_table.csv", index=False)


PRED = ["ESM1b", "EVE", "GEMME", "TranceptEVE_L", "PoET"]
PRED_LABEL = {"ESM1b": "ESM-1b", "EVE": "EVE", "GEMME": "GEMME", "TranceptEVE_L": "TranceptEVE", "PoET": "PoET"}
SETTINGS = [("S1", 0.0, "No shift"), ("S2", 0.5, "Descriptor shift 0.5"), ("S2", 1.0, "Descriptor shift 1"),
            ("S2", 2.0, "Descriptor shift 2"), ("S3", -1.0, "Orphan families"), ("S4", -1.0, "Held-out regions")]
ABLATION_NAMES = [
    ("C_ratio", "ProtCOVER (default)"), ("C_ratio[seq]", "ratio on sequence similarity only"),
    ("C_ratio[depth]", "ratio on alignment depth only"), ("C_ratio[emb]", "ratio on embedding distance only"),
    ("C_ratio[main-seq]", "ratio without sequence similarity"), ("C_ratio[main-depth]", "ratio without alignment depth"),
    ("C_ratio[main-emb]", "ratio without embedding distance"), ("C_ratio[support]", "ratio without length"),
    ("C_ratio[main+scores]", "ratio with score summaries added"), ("C_ratio[gbm]", "ratio by boosted trees"),
    ("C_ratio[ulsif]", "ratio by least-squares fitting"), ("C_ratio[clip5]", "ratio clipped at 5"),
    ("C_ratio[clip100]", "ratio clipped at 100"), ("C_ratio[noclip]", "ratio not clipped"),
    ("C_supp", "ProtCOVER-D"), ("C_supp[seq]", "ProtCOVER-D, sequence similarity only"),
    ("C_supp[depth]", "ProtCOVER-D, alignment depth only"), ("C_supp[emb]", "ProtCOVER-D, embedding distance only"),
    ("C_supp[-seq]", "ProtCOVER-D without sequence similarity"), ("C_supp[-depth]", "ProtCOVER-D without alignment depth"),
    ("C_supp[-emb]", "ProtCOVER-D without embedding distance"), ("P_w", "ProtCOVER-W"),
    ("P_w[gbm]", "ProtCOVER-W, ratio by boosted trees"), ("P_w[ulsif]", "ProtCOVER-W, ratio by least-squares fitting")]


def write_table(path, lines):
    path.write_text("% Generated by scripts/ismb_macros.py from results/ismb/; do not edit.\n" + "\n".join(lines) + "\n",
                    encoding="utf-8", newline="\n")


def empty_table(path, what):
    write_table(path, [r"\begin{tabular}{l}\toprule", rf"\textit{{[{what}: results not available yet]}} \\", r"\bottomrule\end{tabular}"])


def supp_protein(path):
    """Lower class coverage with the family and with the protein as the calibration unit, per cell."""
    p = results_dir() / "ismb" / "cells_ismb_protein.csv"
    if not p.exists():
        return empty_table(path, "protein-level calibration")
    c = pd.read_csv(p)
    c = c[c["population"] == "all"].assign(low=lambda d: d[["cov_path", "cov_benign"]].min(axis=1))
    c = c.set_index(["scenario", "beta", "predictor", "method"])["low"]
    pairs = [("B3_pool", "Family-level"), ("P_w", "ProtCOVER-W"), ("C_ratio", "ProtCOVER")]
    lines = [r"\begin{tabular}{ll" + "ccc" * len(pairs) + "}", r"\toprule",
             " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}}}" for _, n in pairs) + r" \\",
             "".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(pairs))),
             "Split & Predictor & " + " & ".join(["family & protein & diff."] * len(pairs)) + r" \\", r"\midrule"]
    for scen, beta, lab in SETTINGS:
        for k, pred in enumerate(PRED):
            cells = []
            for m, _ in pairs:
                f, q = c[(scen, beta, pred, m)], c[(scen, beta, pred, f"{m}[protein]")]
                cells += [f3(f), f3(q), f"{q - f:+.3f}".replace("-", "$-$")]
            lines.append((lab if k == 0 else "") + f" & {PRED_LABEL[pred]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write_table(path, lines)


def supp_ablations(summary_path, cells_path):
    r = results_dir() / "ismb"
    if not (r / "ablation_summary.csv").exists():
        empty_table(summary_path, "ablations of the default method")
        return empty_table(cells_path, "ablations of the default method")
    t = pd.read_csv(r / "ablation_summary.csv").set_index("method")
    kinds = [("gap_split_descriptor", "Descr."), ("gap_split_orphan", "Orphan"), ("gap_split_region", "Region")]
    lines = [r"\begin{tabular}{l" + "c" * (len(PRED) + len(kinds) + 5) + "}", r"\toprule",
             r" & \multicolumn{" + str(len(PRED)) + r"}{c}{Per predictor} & \multicolumn{" + str(len(kinds)) + r"}{c}{Per kind of split} & & & & & \\",
             rf"\cmidrule(lr){{2-{len(PRED) + 1}}}\cmidrule(lr){{{len(PRED) + 2}-{len(PRED) + len(kinds) + 1}}}",
             "Variant & " + " & ".join(PRED_LABEL[q] for q in PRED) + " & " + " & ".join(n for _, n in kinds)
             + r" & Mean & Max. & Worse & No shift & Set size \\", r"\midrule"]
    for m, name in ABLATION_NAMES:
        if m not in t.index:
            continue
        row = t.loc[m]
        cells = [f3(row[f"gap_{q}"]) for q in PRED] + [f3(row[k]) for k, _ in kinds] + [f3(row["gap_mean"]), f3(row["gap_max"]),
                                                       str(int(row["n_worse_than_default"])), f3(row["gap_no_shift"]),
                                                       f"{row['set_size_mean']:.3f}"]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
        if m in ("C_ratio[noclip]", "C_supp[-emb]"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(summary_path, lines)
    c = pd.read_csv(r / "cells_ismb_ablate.csv")
    c = c[c["population"] == "all"].assign(low=lambda d: d[["cov_path", "cov_benign"]].min(axis=1))
    c = c.set_index(["method", "scenario", "beta", "predictor"])["low"]
    lines = [r"\begin{longtable}{ll" + "c" * len(PRED) + "}", r"\toprule",
             "Variant & Split & " + " & ".join(PRED_LABEL[q] for q in PRED) + r" \\", r"\midrule", r"\endhead"]
    for m, name in ABLATION_NAMES:
        if m not in c.index.get_level_values(0):
            continue
        for k, (scen, beta, lab) in enumerate(SETTINGS):
            lines.append((name if k == 0 else "") + f" & {lab} & " + " & ".join(f3(c[(m, scen, beta, q)]) for q in PRED) + r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{longtable}"]
    write_table(cells_path, lines)


def supp_pfam(sizes_path, results_path):
    r = results_dir() / "ismb"
    if not (r / "pfam_families.csv").exists():
        empty_table(sizes_path, "function-based families")
        return empty_table(results_path, "function-based families")
    t = pd.read_csv(r / "pfam_families.csv").set_index("definition")
    names = [("fam_mm030", "Sequence clusters at 30\\% identity (default)"), ("fam_pfam_arch", "Same set of Pfam clans"),
             ("fam_pfam_any", "Any shared Pfam clan")]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Definition & Families & Single-protein families & Largest family (proteins) & Share of proteins in it \\", r"\midrule"]
    for key, name in names:
        row = t.loc[key]
        lines.append(f"{name} & {int(row['n_families']):,} & {int(row['n_singleton_families']):,} & "
                     f"{int(row['max_family_size']):,} & {100 * row['share_largest']:.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(sizes_path, lines)
    rows = []
    for tag, name in [("sens_pfam_arch", "Same set of Pfam clans"), ("sens_pfam_any", "Any shared Pfam clan")]:
        q = results_dir() / tag / "seed_summary.csv"
        if q.exists():
            df = pd.read_csv(q)
            vals = [shortfall(df, m, SHIFTED)[0] for m in FAMILY]
            rows.append(name + " & " + " & ".join(f"{v.mean():.3f} ({v.max():.3f})" for v in vals) + r" \\")
    if not rows:
        return empty_table(results_path, "function-based families, sensitivity runs")
    lines = [r"\begin{tabular}{l" + "c" * len(FAMILY) + "}", r"\toprule",
             "Family definition & " + " & ".join(NAME[m] for m in FAMILY) + r" \\", r"\midrule"] + rows
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(results_path, lines)


def main():
    text = convert(SRC.read_text(encoding="utf-8"))
    left = [line for line in text.splitlines() if "--" in line]
    if left:
        raise SystemExit("ranges not converted:\n" + "\n".join(left[:10]))
    OUT.mkdir(parents=True, exist_ok=True)
    (results_dir() / "ismb").mkdir(parents=True, exist_ok=True)
    (OUT / "macros.tex").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT / 'macros.tex'} ({text.count(chr(10))} lines)")
    M = {}
    main_macros(M)
    overview_macros(M)
    protein_macros(M)
    ablation_macros(M)
    pfam_macros(M)
    embedding_macros(M)
    old = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", text))
    clash = sorted(set(M) & old)
    assert not clash, f"macro names already used by macros.tex: {clash}"
    assert all(k.isalpha() for k in M), [k for k in M if not k.isalpha()]
    lines = ["% Generated by scripts/ismb_macros.py from results/; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    (OUT / "macros_ismb.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    table_newprotein(OUT / "newprotein.tex")
    supp_protein(OUT / "supp_protein.tex")
    supp_ablations(OUT / "supp_ablation_summary.tex", OUT / "supp_ablation_cells.tex")
    supp_pfam(OUT / "supp_pfam_sizes.tex", OUT / "supp_pfam_results.tex")
    supp_embedding(OUT / "supp_embedding.tex")
    print(f"wrote macros_ismb.tex ({len(M)} macros) and newprotein.tex")
    for k, v in M.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
