# Post hoc analysis: alignment depth for the evaluation on proteins outside the benchmark

Written on 2026-12-24, after the pre-registered evaluations on the new proteins
(`docs/preregistration_unseen.md`, `docs/preregistration_unseen_esm2.md`) were run and
reported (`docs/unseen_results.md`), and before the analysis below was run on the real labels.
It is fixed when it is committed and pushed. After that, nothing in it may be changed; if a
bug is found afterwards, it is fixed, the analysis is rerun, and both the bug and the change
are reported.

This is not a pre-registered test. Its results are reported as post hoc, next to the
pre-registered verdicts, and they replace none of them.

## Why

The pre-registered evaluation used alignment-free descriptors, because the new proteins have
no alignments. A reviewer asked why no alignments were built for them, since alignment depth
is the descriptor that mattered most under descriptor shift on the benchmark. The benchmark's
own depth is the sum of ProteinGym's sequence weights, and those alignments come from four
recipes (2,377 proteins Invitae, 56 ColabFold, 53 EVE, 39 popEVE). A depth built for the new
proteins alone would not be comparable with it. So one search gives a depth to both sides,
and the evaluation is repeated with the full descriptor set.

## What was seen before this document was fixed

- Every result of the two pre-registered evaluations on the new proteins, with their
  verdicts, and every analysis in `docs/unseen_results.md`. This is why the analysis is
  post hoc.
- The label-free results of the search (`results/ismb/alignment_depth_summary.json`): hits
  per protein, and the rank correlation with ProteinGym's depth on the benchmark proteins
  (below).
- A rerun of seed 0 of the pre-registered ESM-1b evaluation with the script of this commit,
  to check that the alignment-free path is unchanged: the 216 rows of its metrics match the
  stored ones (largest difference 2e-16). Its output was deleted.
- A dry run of `scripts/run_unseen.py --depth u50 --dry-run` to test the code path: 300
  random test families, labels randomly permuted, seed 0, alpha 0.1. Its label-free
  diagnostics were seen: descriptor means of calibration and test families (mean log depth
  6.75 and 6.34), and the effective sample size of the calibration weights (0.89 of the
  calibration families; about 0.99 in the alignment-free dry run of October). No metric was
  looked at, and metrics on permuted labels carry no information about the real ones. Its
  outputs were deleted.
- Nothing else: no method has been run on the real labels of the new proteins with these
  descriptors.

## The depth

Declared in `configs/default.yaml` (`experiment.ismb.alignments`) on 2026-12-24, before any
search; this commit is the first public record of that entry and comes after the search.
The search reads no label and no predictor score.

- Database: UniRef50, release 2026_04 of 2026-11-04 (41,243,524 clusters; SHA-256 of
  `uniref50.fasta.gz`: `ddaae384703787f405e3ef8cad9723eb3ed2757617452cd0a71417c6b369288f`).
- Program: MMseqs2 20-ae60e. `mmseqs search` with three iterations, sensitivity 5.7, E-value
  0.001 for listing a hit and for taking it into the profile, at least half of the query
  covered, `--max-seqs 20000`, other settings at their defaults
  (`scripts/build_alignment_depth.py`).
- Queries: all 2,525 benchmark proteins and all 12,225 new proteins, in one run.
- Depth of a protein: its number of hits. It takes the place of ProteinGym's sum of sequence
  weights, and the number of hits divided by the length takes the place of the weights per
  position, so the descriptors `log_neff` and `log_neff_L` keep their formulas. No sequence
  weights are computed: UniRef50 is clustered at 50% identity, and ProteinGym's weights only
  merge sequences within 80% identity.
- File: `data/alignment_depth_uniref50.tsv` (SHA-256
  `6de5e54e76d804fbca1e467bb9094929b6a7a6d672f74d8c088e026b24f5e8f8`).

Facts about the result, all label-free:

- Every protein has at least one hit. Median: 991 hits (benchmark), 729 (new).
- The limit of 20,000 applies to each iteration, and the result keeps the hits of all
  iterations, so counts go up to 33,315. For 736 proteins (62 benchmark, 674 new) the count is
  20,000 or more and is a lower bound of the depth. The declaration said "at most 20,000 hits
  per query"; that was wrong, and nothing was changed after it was found.
- Spearman rank correlation with ProteinGym's depth on the 2,525 benchmark proteins: 0.667
  for the depth and 0.756 for the depth per position (by source, depth and depth per
  position: Invitae 0.670 and 0.758, ColabFold 0.616 and 0.658, EVE 0.708 and 0.759, popEVE
  0.764 and 0.850). The new depth is another quantity than ProteinGym's, not a copy of it.
- One machine setting was changed after the declaration and before any search: the memory
  limit that decides in how many parts the database is searched (20G instead of 16G).

## The analysis

As `docs/preregistration_unseen.md` and `docs/preregistration_unseen_esm2.md`, with one
change: the descriptors.

- Data, variants, families, populations (U, Ustrict, Ulen), seeds, splits, base model (raw
  score only), methods, alphas and endpoints: unchanged. Both predictors (ESM-1b, ESM2-150M).
- Descriptors: the configuration of the benchmark's main run, that is maximum identity to
  training proteins, the two depth descriptors, embedding distance to the nearest training
  protein, and log length. The depth of benchmark proteins and of new proteins comes from the
  search above. ProteinGym's depth is not used anywhere in this analysis, also not for the
  calibration families or for tuning the gate.
- Consequences inside the methods, as on the benchmark: GWCP bins are maximum identity
  crossed with terciles of the depth (not of the embedding distance), and the gate uses
  identity, depth and embedding distance.
- Settings as in `configs/default.yaml` at the commit that adds this file.

## What is reported

A difference in shortfall smaller than 0.01 is treated as no difference, as before. (The
worse-class shortfall of the earlier documents is the quantity that the paper now calls
under-coverage.)

1. The four statements U1 to U4 of the pre-registration, evaluated with the same code
   (`scripts/score_unseen.py`) for both predictors and for the primary and secondary
   populations. They are reported as post hoc outcomes, each next to its pre-registered
   verdict.
2. For each method and population: the worse-class shortfall with the depth descriptors, the
   one of the pre-registered alignment-free run, and their difference. The question is
   whether the depth changes ProtCOVER's shortfall, or its difference to GWCP and to HCP, by
   0.01 or more.
3. Mean set size, the share of test families with an infinite threshold, and the effective
   sample size of the calibration weights, with and without the depth.

Every number is reported whatever it shows. If the depth changes nothing, that is the
result.

## Commands

```
python scripts/build_alignment_depth.py db       # needs the UniRef50 file; about 300 GB of disk
python scripts/build_alignment_depth.py search   # about 3 hours on 12 threads
python scripts/build_alignment_depth.py depth    # data/alignment_depth_uniref50.tsv (committed)
python scripts/run_unseen.py --depth u50 --tag unseen_u50
python scripts/summarize.py --tag unseen_u50 --skip-support
python scripts/score_unseen.py --tag unseen_u50
python scripts/run_unseen.py --depth u50 --predictor ESM2_150M --tag unseen_u50_esm2
python scripts/summarize.py --tag unseen_u50_esm2 --skip-support
python scripts/score_unseen.py --tag unseen_u50_esm2 --predictor ESM2_150M
```

## Known caveats (stated in advance)

- The results of the pre-registered evaluation were known when this analysis was designed.
  The design choices that could be made with that knowledge are few (the database, the search
  settings, the definition of the depth), and all were fixed before the search and before any
  method was run with the new descriptors.
- The methods were developed on the benchmark with ProteinGym's depth. Here the calibration
  families get another depth, which agrees with it only moderately (rank correlation 0.67 to
  0.76). A change in the results can come from the new proteins having a depth at last, or
  from the benchmark proteins having another one. This analysis does not separate the two.
- The count is capped for 5.5% of the new proteins and 2.5% of the benchmark proteins. The
  descriptors use the logarithm of the depth, so these proteins sit at the top of the scale
  either way, but their order among themselves is lost.
- A hit must cover half of the query. For long proteins with many domains this counts
  full-length relatives only, so their depth is low compared with a count per domain.
- Every caveat of `docs/preregistration_unseen.md` applies, including that the shift between
  the benchmark and the new proteins may lie in the predictor's accuracy and not in any
  label-free descriptor. In that case no descriptor, depth included, can correct it.
