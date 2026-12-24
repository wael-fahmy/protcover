"""Function-based family definitions from Pfam clans (declared in configs/default.yaml, experiment.ismb.pfam).

Reads data/pfam_domains.tsv and data/pfam_clans.tsv (scripts/fetch_pfam.py) and
data/processed/families.parquet, and adds two family columns to that file:

  fam_pfam_any   proteins linked when they share at least one clan, or the default sequence cluster
  fam_pfam_arch  proteins linked when they have the same set of clans, or the default sequence cluster

A Pfam family without a clan counts as a clan of its own. Families are connected components,
named after their lexicographically smallest protein, as for fam_hc. No label and no score is read.

Also writes results/ismb/pfam_families.csv (sizes of both definitions and the pre-declared choice
between them).

Usage: python scripts/build_pfam_families.py [--check]     (--check: sizes only, write nothing)
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from protcover.config import ROOT, load_config, processed_dir, results_dir


def clan_sets(proteins):
    dom = pd.read_csv(ROOT / "data" / "pfam_domains.tsv", sep="\t", keep_default_na=False).set_index("protein_id")
    clan = pd.read_csv(ROOT / "data" / "pfam_clans.tsv", sep="\t", keep_default_na=False).set_index("pfam")["clan"]
    out = []
    for pid in proteins:
        pf = [p for p in dom["pfam"].get(pid, "").split(";") if p]
        out.append(frozenset(clan.get(p, "") or p for p in pf))  # no clan: the Pfam family stands for itself
    return out


def components(n, pairs, names):
    i = np.array([a for a, _ in pairs], int)
    j = np.array([b for _, b in pairs], int)
    lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)[1]
    rep = pd.Series(names, index=lab).groupby(level=0).min()
    return rep.loc[lab].to_numpy()


def chain(groups):
    """Edges that connect all members of each group (a path is enough for connected components)."""
    return [(g[k], g[k + 1]) for g in groups for k in range(len(g) - 1)]


def build(fam, base_col, sets=None):
    """(fam_pfam_any, fam_pfam_arch, clan sets) for the proteins of `fam`; `sets` (one frozenset of
    clans per protein) defaults to the sets read from the data files."""
    names = fam["protein_id"].to_numpy()
    n = len(names)
    sets = clan_sets(names) if sets is None else sets
    idx = pd.Series(np.arange(n))
    seq_edges = chain([g.to_numpy() for _, g in idx.groupby(fam[base_col].to_numpy())])
    by_clan = {}
    for i, s in enumerate(sets):
        for c in s:
            by_clan.setdefault(c, []).append(i)
    by_arch = {}
    for i, s in enumerate(sets):
        if s:
            by_arch.setdefault(s, []).append(i)
    any_col = components(n, seq_edges + chain(list(by_clan.values())), names)
    arch_col = components(n, seq_edges + chain(list(by_arch.values())), names)
    return any_col, arch_col, sets


def describe(fam, col, nvar):
    size = fam.groupby(col).size()
    fv = fam.assign(n=fam["protein_id"].map(nvar)).groupby(col)["n"].sum()
    return {"definition": col, "n_families": len(size), "n_singleton_families": int((size == 1).sum()),
            "max_family_size": int(size.max()), "share_largest": size.max() / len(fam),
            "n_families_ge10_proteins": int((size >= 10).sum()), "variants_per_family_median": float(fv.median()),
            "variants_per_family_max": int(fv.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="print the sizes and write nothing")
    args = ap.parse_args()
    cfg = load_config()
    max_share = cfg["experiment"]["ismb"]["pfam"]["max_share"]
    path = processed_dir(cfg) / "families.parquet"
    fam = pd.read_parquet(path).drop(columns=["fam_pfam_any", "fam_pfam_arch"], errors="ignore")
    base = cfg["experiment"]["family_def"]
    fam["fam_pfam_any"], fam["fam_pfam_arch"], sets = build(fam, base)
    nvar = pd.read_parquet(processed_dir(cfg) / "variants.parquet", columns=["protein_id"]).groupby("protein_id").size()
    rows = [describe(fam, c, nvar) for c in [base, "fam_pfam_any", "fam_pfam_arch"]]
    tab = pd.DataFrame(rows)
    share_any = tab.set_index("definition").loc["fam_pfam_any", "share_largest"]
    chosen = "fam_pfam_arch" if share_any > max_share else "fam_pfam_any"
    tab["function_based_definition"] = chosen
    tab["n_proteins_with_domain"] = sum(bool(s) for s in sets)
    print(tab.to_string(index=False))
    print(f"largest fam_pfam_any family: {100 * share_any:.1f}% of the proteins (limit {100 * max_share:.0f}%) "
          f"-> function-based definition: {chosen}")
    # Each function-based family must be a union of default sequence families.
    for c in ("fam_pfam_any", "fam_pfam_arch"):
        assert fam.groupby(base)[c].nunique().max() == 1, c
    if args.check:
        return
    out = results_dir() / "ismb"
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "pfam_families.csv", index=False)
    tmp = path.with_suffix(".tmp.parquet")
    fam.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    print(f"added fam_pfam_any and fam_pfam_arch to {path}")


if __name__ == "__main__":
    main()
