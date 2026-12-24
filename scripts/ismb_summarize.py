"""Summaries of the comparisons added after the RECOMB 2027 reviews (run_experiments.py --ismb-only).

Reads results/raw/<tag>/seed*/perfamily.parquet and writes, under results/ismb/:
  cells_<tag>.csv      one row per (scenario, beta, predictor, method, population): family-weighted
                       pathogenic and benign coverage, worse-class coverage and under-coverage (column gap)
                       (mean over seeds, with the seed-to-seed s.d.), and mean set size
  protein_level.csv    (tag ismb_protein) protein-level against family-level calibration units:
                       per cell and population, the paired difference in worse-class coverage
                       (protein unit minus family unit), mean over seeds, s.d. and range
  ablation_summary.csv (tag ismb_ablate) per method: under-coverage (columns gap_*) over the shifted cells (mean,
                       maximum, mean per predictor), the number of cells where it is larger or
                       smaller than the default method's by more than the 0.01 margin, the gap
                       without shift and the mean set size
Every tag is first checked against the main run: the unchanged methods of the tag must reproduce
results/main/seed_summary.csv, and the tag must have all ten seeds.
Populations: "all" test families (primary: the two units weight the calibration families
differently, so the threshold moves for every test family) and "multi", the test families with two
or more proteins (a secondary cut of about 70 families per cell).

Usage: python scripts/ismb_summarize.py [--tags ismb_protein ismb_ablate ...]
"""
import argparse

import numpy as np
import pandas as pd

from protcover.config import load_config, processed_dir, results_dir

KEYS = ["scenario", "beta", "predictor", "method"]
PAIRS = {"B3_pool[protein]": "B3_pool", "P_w[protein]": "P_w", "C_ratio[protein]": "C_ratio"}


def load(tag):
    parts = sorted((results_dir() / "raw" / tag).glob("seed*/perfamily.parquet"))
    if not parts:
        raise SystemExit(f"no results under results/raw/{tag}")
    pf = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    pf = pf[np.isclose(pf["alpha"], 0.1) & pf["cc"]]
    pf["beta"] = pf["beta"].fillna(-1.0)  # S3 and S4 have no beta; keep them through groupby
    return pf, len(parts)


def seed_level(pf):
    """Per (cell, method, seed): family-weighted class coverages, their minimum, and set size."""
    pf = pf.assign(cp=pf["k_path"] / pf["n_path"].where(pf["n_path"] > 0),
                   cb=pf["k_benign"] / pf["n_benign"].where(pf["n_benign"] > 0),
                   sz=pf["size"] / pf["n"])
    g = pf.groupby(KEYS + ["seed"])
    out = g.agg(cov_path=("cp", "mean"), cov_benign=("cb", "mean"), set_size=("sz", "mean"),
                n_families=("family", "size")).reset_index()
    out["worst"] = out[["cov_path", "cov_benign"]].min(axis=1)
    out["gap"] = (0.9 - out["worst"]).clip(lower=0.0)
    return out


def cells(sl):
    g = sl.groupby(KEYS)
    out = g[["cov_path", "cov_benign", "worst", "set_size", "n_families"]].mean()
    out["worst_sd_seeds"] = g["worst"].std(ddof=1)
    out["n_seeds"] = g["seed"].nunique()
    # The gap of a cell is taken on the seed-averaged coverages, as in the paper's tables.
    out["gap"] = (0.9 - out[["cov_path", "cov_benign"]].min(axis=1)).clip(lower=0.0)
    return out.reset_index()


REFERENCE = ["B3_pool", "P_w", "C_ratio", "C_supp"]
MARGIN = 0.01


def check_reference(tab, tag, n_seeds):
    """The unchanged methods of a run must reproduce the main run, cell by cell."""
    if n_seeds != 10:
        raise SystemExit(f"{tag}: {n_seeds} seeds, expected 10")
    main = pd.read_csv(results_dir() / "main" / "seed_summary.csv")
    main = main[np.isclose(main["alpha"], 0.1) & main["cc"]].assign(beta=lambda d: d["beta"].fillna(-1.0))
    t = tab[(tab["population"] == "all") & tab["method"].isin(REFERENCE)]
    j = t.merge(main, on=KEYS, how="left", validate="one_to_one")
    assert j["cov_path_family_mean"].notna().all(), "reference cells missing from the main run"
    diff = max((j["cov_path"] - j["cov_path_family_mean"]).abs().max(),
               (j["cov_benign"] - j["cov_benign_family_mean"]).abs().max(),
               (j["set_size"] - j["set_size_family_mean"]).abs().max())  # set size here is the mean over families
    print(f"{tag}: {len(j)} reference cells ({', '.join(sorted(t['method'].unique()))}) against the main run, "
          f"largest difference {diff:.1e}")
    if diff > 1e-9:
        raise SystemExit(f"{tag}: the unchanged methods do not reproduce the main run")


def ablation_summary(tab, default="C_ratio"):
    t = tab[tab["population"] == "all"]
    shifted = t[t["scenario"] != "S1"]
    base = shifted[shifted["method"] == default].set_index(KEYS[:3])["gap"]
    rows = []
    for m, g in shifted.groupby("method"):
        gap = g.set_index(KEYS[:3])["gap"]
        d = gap - base.reindex(gap.index)
        row = {"method": m, "gap_mean": gap.mean(), "gap_max": gap.max(), "n_cells": len(gap),
               "n_worse_than_default": int((d > MARGIN).sum()), "n_better_than_default": int((d < -MARGIN).sum()),
               "gap_no_shift": t[(t["scenario"] == "S1") & (t["method"] == m)]["gap"].mean(),
               "worst_mean": g["worst"].mean(), "set_size_mean": g["set_size"].mean()}
        row.update({f"gap_{p}": v for p, v in g.groupby("predictor")["gap"].mean().items()})
        # By kind of split: the descriptor shift is built from two of the descriptors, the other two splits are not.
        row.update({f"gap_split_{k}": g[g["scenario"] == s]["gap"].mean()
                    for k, s in [("descriptor", "S2"), ("orphan", "S3"), ("region", "S4")]})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["ismb_protein"])
    ap.add_argument("--no-check", action="store_true", help="skip the check against the main run (smoke runs only)")
    ap.add_argument("--ablation", action="store_true", help="write an ablation summary for a tag other than ismb_ablate")
    args = ap.parse_args()
    cfg = load_config()
    fam_col = cfg["experiment"]["family_def"]
    fam = pd.read_parquet(processed_dir(cfg) / "families.parquet")
    multi = set(fam.groupby(fam_col).size().loc[lambda s: s >= 2].index)
    out_dir = results_dir() / "ismb"
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag in args.tags:
        pf, n_seeds = load(tag)
        pops = {"all": pf, "multi": pf[pf["family"].isin(multi)]}
        sl = pd.concat([seed_level(p).assign(population=name) for name, p in pops.items()], ignore_index=True)
        tab = pd.concat([cells(sl[sl["population"] == name]).assign(population=name) for name in pops],
                        ignore_index=True)
        if not args.no_check:
            check_reference(tab, tag, n_seeds)
        tab.to_csv(out_dir / f"cells_{tag}.csv", index=False)
        print(f"{tag}: {n_seeds} seeds, {tab['method'].nunique()} methods, wrote cells_{tag}.csv")
        if tag in ("ismb_ablate", "ismb_embed") or args.ablation:
            ablation_summary(tab).to_csv(out_dir / ("ablation_summary.csv" if tag == "ismb_ablate"
                                                    else f"ablation_summary_{tag}.csv"), index=False)
            print("wrote the ablation summary")
        if tag == "ismb_protein":
            rows = []
            for prot, base in PAIRS.items():
                a = sl[sl["method"] == prot].set_index(["population"] + KEYS[:3] + ["seed"])
                b = sl[sl["method"] == base].set_index(["population"] + KEYS[:3] + ["seed"])
                d = (a[["worst", "cov_path", "cov_benign", "set_size"]] - b[["worst", "cov_path", "cov_benign", "set_size"]])
                d = d.dropna().reset_index()
                g = d.groupby(["population"] + KEYS[:3])
                r = g.agg(diff_worst=("worst", "mean"), diff_worst_sd=("worst", lambda x: x.std(ddof=1)),
                          diff_path=("cov_path", "mean"), diff_benign=("cov_benign", "mean"),
                          diff_set_size=("set_size", "mean"), n_seeds=("seed", "nunique")).reset_index()
                rows.append(r.assign(method=base, compared="protein unit minus family unit"))
            pd.concat(rows, ignore_index=True).to_csv(out_dir / "protein_level.csv", index=False)
            print("wrote protein_level.csv")


if __name__ == "__main__":
    main()
