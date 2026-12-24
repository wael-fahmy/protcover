"""Pfam domains and clans of the benchmark proteins, for the function-based family definition.

Writes
  data/pfam_domains.tsv   protein_id, uniprot, pfam (Pfam accessions of the UniProtKB entry, ';'-joined,
                          empty when the entry lists none or the protein has no UniProt entry)
  data/pfam_clans.tsv     pfam, clan (Pfam accession and its clan accession; empty when it has no clan)

Sources: the UniProtKB REST API (cross-references to Pfam of the accessions in data/uniprot_map.tsv)
and Pfam-A.clans.tsv of the current Pfam release at the EBI. Only public UniProt accessions are
sent. Both output files are small and are meant to be committed, so that the pipeline does not
depend on the services being available.

Usage: python scripts/fetch_pfam.py
"""
import gzip
import io
import time

import pandas as pd
import requests

from protcover.config import ROOT, load_config, processed_dir

MAP = ROOT / "data" / "uniprot_map.tsv"
UNIPROT = "https://rest.uniprot.org/uniprotkb/accessions"
CLANS = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.clans.tsv.gz"
HEADERS = {"User-Agent": "protcover-research-script"}
BATCH = 100


def get(url, **kw):
    for attempt in range(4):
        r = requests.get(url, headers=HEADERS, timeout=120, **kw)
        if r.status_code == 200:
            return r
        time.sleep(3 * (attempt + 1))
    r.raise_for_status()
    return r


def fetch_domains(accessions):
    rows = {}
    for i in range(0, len(accessions), BATCH):
        part = accessions[i:i + BATCH]
        r = get(UNIPROT, params={"accessions": ",".join(part), "fields": "accession,xref_pfam", "format": "tsv"})
        lines = r.text.strip().splitlines()
        assert lines[0].split("\t")[:2] == ["Entry", "Pfam"], lines[0]
        for line in lines[1:]:
            acc, _, pf = line.partition("\t")
            rows[acc] = ";".join(sorted(x for x in pf.strip().split(";") if x))
        time.sleep(0.3)
    return rows


def main():
    cfg = load_config()
    proteins = pd.read_parquet(processed_dir(cfg) / "proteins.parquet", columns=["protein_id"])
    m = pd.read_csv(MAP, sep="\t")[["protein_id", "uniprot"]]
    out = proteins.merge(m, on="protein_id", how="left")
    accs = sorted(out["uniprot"].dropna().unique())
    dom = fetch_domains(accs)
    missing = [a for a in accs if a not in dom]
    out["pfam"] = out["uniprot"].map(dom).fillna("")
    out["uniprot"] = out["uniprot"].fillna("")
    out.sort_values("protein_id").to_csv(ROOT / "data" / "pfam_domains.tsv", sep="\t", index=False, lineterminator="\n")

    raw = gzip.decompress(get(CLANS).content).decode("utf-8")
    clans = pd.read_csv(io.StringIO(raw), sep="\t", header=None, usecols=[0, 1], names=["pfam", "clan"]).fillna("")
    used = sorted({p for s in out["pfam"] for p in s.split(";") if p})
    clans = clans[clans["pfam"].isin(used)].sort_values("pfam")
    absent = sorted(set(used) - set(clans["pfam"]))
    clans.to_csv(ROOT / "data" / "pfam_clans.tsv", sep="\t", index=False, lineterminator="\n")
    print(f"{len(out)} proteins, {int((out['uniprot'] != '').sum())} with a UniProt entry, "
          f"{int((out['pfam'] != '').sum())} with at least one Pfam domain; {len(used)} Pfam families, "
          f"{int((clans['clan'] != '').sum())} of them in a clan")
    if missing:
        print(f"accessions not returned by UniProt (treated as without domains): {missing}")
    if absent:
        print(f"Pfam accessions absent from the clan file (treated as without a clan): {absent}")


if __name__ == "__main__":
    main()
