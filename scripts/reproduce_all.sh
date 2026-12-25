#!/usr/bin/env bash
# Reproduce every result, figure, table and the paper PDF from scratch.
# Run from the repository root:  bash scripts/reproduce_all.sh
# PYTHON can point at a specific interpreter (default: .venv, else python).
# Several hours on a 16-core CPU; see README.md for measured runtimes.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/Scripts/python.exe ]]; then PYTHON=.venv/Scripts/python.exe
  elif [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python
  else PYTHON=python; fi
fi
export PYTHON

# Data and families.
bash data/download.sh
# data/uniprot_map.tsv and data/esm2_t12_35M_meanpool.npz are committed; refresh with
#   $PYTHON scripts/fetch_uniprot_map.py
#   $PYTHON scripts/embed_esm2.py   (needs requirements-embed.txt; about 25 min on CPU)
$PYTHON scripts/build_dataset.py
$PYTHON scripts/build_families.py
$PYTHON -m pytest -q

# Experiments (deployment-realistic base model: raw score only): main run, then the three
# family-definition sensitivity runs.
bash scripts/run_parallel.sh main --scenarios S1 S2 S3 S4
bash scripts/run_parallel.sh sens_mm050 --scenarios S1 S2 S3 S4 --family-def fam_mm050 --no-ablations
bash scripts/run_parallel.sh sens_hc --scenarios S1 S2 S3 S4 --family-def fam_hc --no-ablations
bash scripts/run_parallel.sh sens_remote --scenarios S1 S2 S3 S4 --family-def fam_remote --no-ablations
# Transductive base model: adds the within-protein standardized score and the variant-count descriptor.
bash scripts/run_parallel.sh standardized --scenarios S1 S2 S3 S4 --no-ablations --standardized
# Alignment-free descriptors (no alignment depth), as for proteins without an MSA.
bash scripts/run_parallel.sh nomsa --scenarios S1 S2 S3 S4 --no-msa --no-ablations
# Strict S4: whole embedding regions only.
bash scripts/run_parallel.sh s4strict --scenarios S4s --no-ablations
# Comparisons added after the second review: one variant per family, richer feature classes, ratio-fit shares,
# group weighting on bins of the ratio and conditional calibration on group weighting's bins.
bash scripts/run_parallel.sh review --review-only --scenarios S1 S2 S3 S4 S4s
# Stress test S5: a label-based shift that violates A2 on purpose.
bash scripts/run_parallel.sh stress_s5 --scenarios S5 --no-ablations
$PYTHON scripts/summarize.py --tag main
for tag in sens_mm050 sens_hc sens_remote standardized nomsa s4strict review stress_s5; do
  $PYTHON scripts/summarize.py --tag "$tag" --skip-support
done
# Audit of the conditional-calibration threshold against an independent primal computation.
for s in S1 S2 S3 S4; do $PYTHON scripts/audit_thresholds.py --scenarios "$s" --n-fam 3; done
$PYTHON scripts/audit_thresholds.py --summarize

# External temporal evaluation (pre-registered in docs/preregistration_external.md).
bash data/external/download.sh
$PYTHON -I scripts/build_external.py
$PYTHON scripts/run_external.py --base realistic --tag external
$PYTHON scripts/run_external.py --base main --tag external_main
$PYTHON scripts/summarize.py --tag external --skip-support
$PYTHON scripts/summarize.py --tag external_main --skip-support
# Exploratory, not pre-registered: proteins of any length, Brandes et al. scores on both sides.
$PYTHON scripts/run_external.py --base realistic --tag external_all --all-lengths
$PYTHON scripts/summarize.py --tag external_all --skip-support
$PYTHON scripts/score_external.py --tags external external_main external_all

# Evaluation on proteins outside the benchmark (pre-registered in docs/preregistration_unseen.md).
# data/esm2_t12_35M_meanpool_unseen.npz is committed; refresh with
#   $PYTHON -I scripts/embed_esm2_unseen.py   (needs requirements-embed.txt)
bash data/unseen/download.sh
$PYTHON -I scripts/build_unseen.py
$PYTHON scripts/run_unseen.py --tag unseen
$PYTHON scripts/summarize.py --tag unseen --skip-support
$PYTHON scripts/score_unseen.py --tag unseen
$PYTHON scripts/long_family_diagnostics.py  # exploratory: the ratio and the gate on the longest new proteins
# Second predictor (docs/preregistration_unseen_esm2.md): ESM2 scores computed here
# (needs requirements-embed.txt; estimated at 11 h or more on 8 threads).
$PYTHON -I scripts/score_esm2.py --threads 8
$PYTHON scripts/esm2_validity.py   # pre-registered check before the evaluation (mean AUC above 0.5)
$PYTHON scripts/run_unseen.py --predictor ESM2_150M --tag unseen_esm2
$PYTHON scripts/summarize.py --tag unseen_esm2 --skip-support
$PYTHON scripts/score_unseen.py --tag unseen_esm2 --predictor ESM2_150M
# Post hoc (docs/posthoc_unseen_alignment_depth.md): the same evaluation with an alignment depth from one
# search for benchmark and new proteins. data/alignment_depth_uniref50.tsv is committed; to rebuild it,
# download uniref50.fasta.gz (release 2026_04) to data/raw/uniref50/ and run
#   $PYTHON scripts/build_alignment_depth.py db && $PYTHON scripts/build_alignment_depth.py search \
#     && $PYTHON scripts/build_alignment_depth.py depth      (about 300 GB of disk, 3 hours of search)
$PYTHON scripts/run_unseen.py --depth u50 --tag unseen_u50
$PYTHON scripts/summarize.py --tag unseen_u50 --skip-support
$PYTHON scripts/score_unseen.py --tag unseen_u50
$PYTHON scripts/run_unseen.py --depth u50 --predictor ESM2_150M --tag unseen_u50_esm2
$PYTHON scripts/summarize.py --tag unseen_u50_esm2 --skip-support
$PYTHON scripts/score_unseen.py --tag unseen_u50_esm2 --predictor ESM2_150M
$PYTHON scripts/analyze_size_effect.py --tag main
$PYTHON scripts/base_model_diagnostics.py
$PYTHON scripts/run_synthetic.py

# Comparisons added after the RECOMB 2027 reviews (declared in configs/default.yaml, experiment.ismb).
# Protein-level calibration units, then ablations of the default method.
bash scripts/run_parallel.sh ismb_protein --scenarios S1 S2 S3 S4 --ismb-only protein
bash scripts/run_parallel.sh ismb_ablate --scenarios S1 S2 S3 S4 --ismb-only descriptors clip estimators
# Second embedding model (ProtT5-XL-U50). data/prot_t5_xl_u50_meanpool.npz is committed; refresh with
#   $PYTHON scripts/embed_prott5.py   (needs requirements-embed.txt; about 6 h on 8 CPU threads)
bash scripts/run_parallel.sh ismb_embed --scenarios S1 S2 S3 S4 --ismb-only embedding
$PYTHON scripts/ismb_summarize.py --tags ismb_protein ismb_ablate ismb_embed   # stops unless the unchanged methods match the main run
# Function-based families from Pfam clans. data/pfam_domains.tsv and data/pfam_clans.tsv are committed; refresh with
#   $PYTHON scripts/fetch_pfam.py
$PYTHON scripts/build_pfam_families.py
bash scripts/run_parallel.sh sens_pfam_arch --scenarios S1 S2 S3 S4 --family-def fam_pfam_arch --no-ablations
bash scripts/run_parallel.sh sens_pfam_any --scenarios S1 S2 S3 S4 --family-def fam_pfam_any --no-ablations
for tag in sens_pfam_arch sens_pfam_any; do
  $PYTHON scripts/summarize.py --tag "$tag" --skip-support
done

# Figures, tables, citation check, paper.
$PYTHON scripts/make_figures.py --tag main
$PYTHON scripts/make_tables.py --tag main
$PYTHON scripts/verify_citations.py
( cd paper && latexmk -pdf -interaction=nonstopmode main.tex )
# Figures, numbers and tables of the comparisons added after the reviews (written to paper/ismb/).
$PYTHON scripts/ismb_figures.py
$PYTHON scripts/ismb_macros.py
