"""Alignment depth of the benchmark proteins and the new proteins from one search pipeline.

Every setting is read from configs/default.yaml, key experiment.ismb.alignments, where the
design is declared with its date. No label and no predictor score is read here.

Steps (run in this order):

  db       build the MMseqs2 database of UniRef50 from the downloaded FASTA file, its index
           for the declared search settings, and the SHA-256 of the FASTA file
  time     the two timing runs on benchmark proteins (10, then 100); writes run times only
  search   the full search: all benchmark proteins and the new proteins (all, or the declared
           sample of new families)
  depth    hits per query -> data/alignment_depth_uniref50.tsv, the summary file, and the
           label-free check against ProteinGym's depth on the benchmark proteins

Usage: python scripts/build_alignment_depth.py STEP
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protcover.config import ROOT, load_config, processed_dir  # noqa: E402
from protcover.families import mmseqs_bin, write_fasta  # noqa: E402

SUMMARY = None  # set in main() from the config key "summary"
SOURCES = ["Invitae", "colabfold", "EVE", "popEVE"]


def settings(cfg):
    a = cfg["experiment"]["ismb"]["alignments"]
    work = ROOT / a["work_dir"]
    work.mkdir(parents=True, exist_ok=True)
    return a, work


def run(args, log):
    """Run one MMseqs2 command, append its output to the log file, return the seconds it took."""
    cmd = [mmseqs_bin()] + [str(x) for x in args]
    t0 = time.time()
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
    return time.time() - t0


def check_version(a):
    v = subprocess.run([mmseqs_bin(), "version"], capture_output=True, text=True, check=True).stdout.strip()
    if v != a["mmseqs_version"]:
        raise SystemExit(f"MMseqs2 is version {v}; the declared version is {a['mmseqs_version']}")


def search_args(a):
    s, m = a["search"], a["machine"]
    return ["--num-iterations", s["num_iterations"], "-s", s["sensitivity"], "-e", s["evalue"],
            "--e-profile", s["e_profile"], "-c", s["min_query_cov"], "--cov-mode", s["cov_mode"],
            "--max-seqs", s["max_seqs"], "--split-memory-limit", m["split_memory_limit"],
            "--threads", m["threads"]]


def update_summary(**items):
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    d.update(items)
    SUMMARY.write_text(json.dumps(d, indent=2) + "\n")


def step_db(cfg):
    a, work = settings(cfg)
    fasta = ROOT / a["database"]["file"]
    h = hashlib.sha256()
    with open(fasta, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    update_summary(database=dict(a["database"], sha256=h.hexdigest(), bytes=fasta.stat().st_size),
                   mmseqs_version=a["mmseqs_version"], search=a["search"], machine=a["machine"])
    log = work / "db.log"
    db = work / "uniref50"
    if not Path(str(db) + ".dbtype").exists():
        t = run(["createdb", fasta, db], log)
        update_summary(createdb_seconds=round(t))
    n = sum(1 for _ in open(str(db) + ".index"))
    update_summary(database_sequences=n)
    print(f"database: {n:,} sequences")
    # The index is built once with the sensitivity and the memory limit of the search, so that
    # each run reads it from disk instead of rebuilding it for every part of the database.
    if not Path(str(db) + ".idx.dbtype").exists():
        t = run(["createindex", db, work / "tmp_index", "-s", a["search"]["sensitivity"],
                 "--split-memory-limit", a["machine"]["split_memory_limit"],
                 "--threads", a["machine"]["threads"]], log)
        update_summary(createindex_seconds=round(t))
    print("index ready")


def timing_ids(cfg):
    """The 10 and the 100 benchmark proteins of the timing runs, as declared."""
    a, _ = settings(cfg)
    t = a["timing"]
    prot = pd.read_parquet(processed_dir(cfg) / "proteins.parquet")[["protein_id", "alignment_source"]]
    rng = np.random.default_rng(t["seed"])
    first = []
    for src in SOURCES:
        ids = np.sort(prot.loc[prot["alignment_source"] == src, "protein_id"].to_numpy())
        first += list(rng.choice(ids, t["first_by_source"][src], replace=False))
    assert len(first) == t["n_first"]
    rest = np.sort(prot.loc[~prot["protein_id"].isin(first), "protein_id"].to_numpy())
    second = first + list(rng.choice(rest, t["n_second"] - t["n_first"], replace=False))
    return first, second


def make_queries(ids, seqs, work, name):
    fasta, db = work / f"{name}.fasta", work / f"q_{name}"
    write_fasta(ids, seqs, fasta)
    run(["createdb", fasta, db], work / f"{name}.log")
    return db


def step_time(cfg):
    a, work = settings(cfg)
    prot = pd.read_parquet(processed_dir(cfg) / "proteins.parquet").set_index("protein_id")
    first, second = timing_ids(cfg)
    out = {}
    for name, ids in (("timing10", first), ("timing100", second)):
        q = make_queries(ids, prot.loc[ids, "sequence"], work, name)
        res = work / f"res_{name}"
        subprocess.run([mmseqs_bin(), "rmdb", str(res)], capture_output=True)
        t = run(["search", q, work / "uniref50", res, work / f"tmp_{name}"] + search_args(a), work / f"{name}.log")
        out[name] = {"n_proteins": len(ids), "residues": int(prot.loc[ids, "length"].sum()), "seconds": round(t)}
        print(name, out[name])
        update_summary(timing=out)
    # Linear reading: seconds = fixed + per_residue * residues.
    r1, r2 = out["timing10"], out["timing100"]
    per_res = (r2["seconds"] - r1["seconds"]) / (r2["residues"] - r1["residues"])
    fixed = r1["seconds"] - per_res * r1["residues"]
    up = pd.read_parquet(processed_dir(cfg) / "unseen_proteins.parquet")
    est = {"fixed_seconds": round(fixed), "seconds_per_1000_residues": round(1000 * per_res, 2),
           "benchmark_residues": int(prot["length"].sum()), "new_residues": int(up["length"].sum())}
    est["hours_benchmark_and_all_new"] = round((fixed + per_res * (est["benchmark_residues"] + est["new_residues"])) / 3600, 1)
    est["hours_benchmark_only"] = round((fixed + per_res * est["benchmark_residues"]) / 3600, 1)
    update_summary(timing_estimate=est)
    print(est)


def full_queries(cfg):
    """Benchmark proteins and the new proteins (all, or the declared sample of new families)."""
    a, _ = settings(cfg)
    bp = pd.read_parquet(processed_dir(cfg) / "proteins.parquet")[["protein_id", "sequence", "length"]].assign(set="benchmark")
    up = pd.read_parquet(processed_dir(cfg) / "unseen_proteins.parquet")[["protein_id", "sequence", "length", "family"]]
    if a["n_sample"] is not None:
        names = np.sort(up["family"].astype(str).unique())
        keep = np.random.default_rng(a["sample_seed"]).choice(names, int(a["n_sample"]), replace=False)
        up = up[up["family"].astype(str).isin(set(keep))]
    q = pd.concat([bp, up.drop(columns="family").assign(set="new")], ignore_index=True)
    assert q["protein_id"].is_unique
    return q


def step_search(cfg):
    a, work = settings(cfg)
    q = full_queries(cfg)
    db = make_queries(q["protein_id"], q["sequence"], work, "full")
    res = work / "res_full"
    subprocess.run([mmseqs_bin(), "rmdb", str(res)], capture_output=True)
    t = run(["search", db, work / "uniref50", res, work / "tmp_full"] + search_args(a), work / "full.log")
    update_summary(full_search={"n_queries": len(q), "n_benchmark": int((q["set"] == "benchmark").sum()),
                                "n_new": int((q["set"] == "new").sum()), "n_sample": a["n_sample"], "seconds": round(t)})
    print(f"search done in {t / 3600:.1f} h")


def step_depth(cfg):
    a, work = settings(cfg)
    q = full_queries(cfg)
    tsv = work / "hits_full.tsv"
    run(["convertalis", work / "q_full", work / "uniref50", work / "res_full", tsv,
         "--format-output", "query", "--threads", a["machine"]["threads"]], work / "full.log")
    counts = {}
    for chunk in pd.read_csv(tsv, header=None, names=["q"], chunksize=5_000_000, dtype=str):
        for k, v in chunk["q"].value_counts().items():
            counts[k] = counts.get(k, 0) + int(v)
    q["n_hits"] = q["protein_id"].map(counts).fillna(0).astype(int)
    q["neff_u50"] = q["n_hits"].astype(float)
    q["neff_u50_L"] = q["neff_u50"] / q["length"]
    out = ROOT / a["output"]
    q[["protein_id", "set", "length", "n_hits"]].to_csv(out, sep="\t", index=False, lineterminator="\n")
    update_summary(output={"file": a["output"], "sha256": hashlib.sha256(out.read_bytes()).hexdigest()})
    cap = a["search"]["max_seqs"]
    info = {"n_queries": len(q), "at_max_seqs": int((q["n_hits"] >= cap).sum()), "no_hit": int((q["n_hits"] == 0).sum()),
            "median_hits_benchmark": float(q.loc[q["set"] == "benchmark", "n_hits"].median()),
            "median_hits_new": float(q.loc[q["set"] == "new", "n_hits"].median())}
    # Label-free check on the benchmark proteins: does the new depth track ProteinGym's depth?
    bp = pd.read_parquet(processed_dir(cfg) / "proteins.parquet")[["protein_id", "msa_neff", "msa_neff_L", "alignment_source"]]
    b = q[q["set"] == "benchmark"].merge(bp, on="protein_id", validate="1:1")
    check = {"all": {"n": len(b), "spearman_neff": round(float(b["neff_u50"].corr(b["msa_neff"], method="spearman")), 4),
                     "spearman_neff_L": round(float(b["neff_u50_L"].corr(b["msa_neff_L"], method="spearman")), 4)}}
    for src, g in b.groupby("alignment_source"):
        check[src] = {"n": len(g), "spearman_neff": round(float(g["neff_u50"].corr(g["msa_neff"], method="spearman")), 4),
                      "spearman_neff_L": round(float(g["neff_u50_L"].corr(g["msa_neff_L"], method="spearman")), 4)}
    update_summary(depth=info, check_against_proteingym=check)
    print(json.dumps({"depth": info, "check": check}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["db", "time", "search", "depth"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    global SUMMARY
    SUMMARY = ROOT / cfg["experiment"]["ismb"]["alignments"]["summary"]
    check_version(cfg["experiment"]["ismb"]["alignments"])
    {"db": step_db, "time": step_time, "search": step_search, "depth": step_depth}[args.step](cfg)


if __name__ == "__main__":
    main()
