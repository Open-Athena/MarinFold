---
marinfold_experiment:
  issue: 397
  title: 'exp: exact-identity filtering and refilled full-corpus sequence KNN'
  kind: evals
  branch: codex/exp397-exact-knn-refill
---

# exp: exact-identity filtering and refilled full-corpus sequence KNN

**Issue:** [#397](https://github.com/Open-Athena/MarinFold/issues/397) · **Kind:** `evals` · **Branch:** `codex/exp397-exact-knn-refill`

## Question

How well does sequence KNN perform when the full 232,090,905-document training corpus is screened using counted alignment identity, including the actual ProteinMPNN sequences, and neighbor lists are refilled after filtering?

## Hypothesis

The earlier deletion-only audit overstates the loss caused by identity filtering because it removes voters without replacements. Broad remote homologs may retain substantial contact signal after exact filtering.

## Background

The December 7 full-corpus run in #325 scored native-contact P@L/2 at 0.648650 on the 95 validation proteins. Removing saved neighbors meeting exact identity >=0.30 and max(query coverage,target coverage)>=0.50 reduced that to 0.415244; count-matched random deletion scored 0.426400. Those results do not measure a refilled KNN baseline. The original #225 filter used estimated identities; #266 redesign sequences inherited their native parents' exclusion status.

## Approach

1. Reuse the same four retained training-document sources and their cached decoded sequences, beside the data on cw-us-east-02a. Preserve historical inputs and outputs.
2. Construct a frozen protection reference from #225's legacy and all-FoldBench references, plus the exact query sequences used in #325. Screen the entire corpus at sensitivity 7.5 with exact identity and a generous candidate limit, recording truncation and heuristic-search limitations.
3. Apply a single global document exclusion list: any discovered alignment with counted identity >=0.30 and max(ungapped query span/query length, ungapped target span/target length)>=0.50 excludes that training document for every query. Independently screen emitted native and redesign sequences.
4. Search the surviving corpus and refill top-10 lists. Validate selected neighbors against all protected sequences; investigate remaining above-threshold hits before interpreting results.
5. Score the fixed 95 natural eval-val proteins from the blog comparison, using unchanged native and full-substitution truth, resolved residues, >=6 and >=24 separation, and P@L, P@L/2, P@L/5. Keep eval-test contact scores unread. Report original, deletion-only and refilled results with paired protein bootstrap intervals, neighbor counts and source composition.

## Success criteria

A traceable filter manifest and corpus inventory; actual refilled neighbor alignments and contacts; reproducible validation-only scores and per-input timings; a report distinguishing the effect of removing above-threshold matches from simply losing neighbors. Do not infer the effect of retraining MarinFold from this retrieval experiment.

## Results

The implementation is complete; the production experiment is waiting for working
CoreWeave object-storage credentials. No full-corpus result is available yet.

Local validation reproduces all **570** archived validation scores (95 proteins,
two contact definitions, three budgets). The end-to-end worker test exercises
all four source types, filtering, database subsetting, replacement-neighbor
retrieval, repeated exclusion/refill, all-pairs verification and contact recovery
using a small locally packaged subset of archived sequences and contacts. Its
scores are not scientific results for the full corpus.

Three remote smoke attempts stopped before reading any training shards:
`/bizon/exp397-knn-smoke-a01` exposed a standalone import-path issue;
`smoke-a02` exposed an fsspec configuration-type issue; `smoke-a03` reached the
storage call but had no forwarded credentials. These implementation issues have
been addressed, and the launcher now checks storage access before submitting.
Both saved workstation CoreWeave credential configurations return HTTP 403 for
the existing #325 artifacts. The current Iris runtime delivers explicitly
forwarded credentials as secret files; cluster submission permission alone does
not supply training-bucket access. No jobs are currently running for #397.

The frozen inputs contain **1,844 distinct protection sequences** from 3,375
source records and exactly **95 eval-val proteins**. The corpus has **8,942
shards**, with **61.17 GB** of cached sequence FASTAs; all large reads and outputs
stay in `cw-us-east-02a`. The production allocation is 48 CPUs, 128 GB RAM and
900 GB scratch at batch priority, with no GPU.

The pinned input bundle is public at
[inputs.tar.gz](https://huggingface.co/buckets/open-athena/MarinFold/resolve/data/exp397-exact-knn-refill/inputs.tar.gz).
The complete launch, recovery, scoring and publication commands are in
[REPRODUCE.txt](REPRODUCE.txt). [plots/summary.pdf](plots/summary.pdf) records the
current experiment status.

### Measurement details

The primary comparison is original KNN versus globally filtered, refilled KNN.
Two deletion-only controls distinguish matches to the individual query from
documents excluded by any protection sequence. A final diagnostic deletes
short-coverage neighbors from the refilled lists without refilling again.

Global filtering uses sensitivity 7.5, a one-million-candidate prefilter limit,
alignment mode 3 with backtraces, and an E-value reporting ceiling of 1,000.
The worker counts identical non-gap aligned columns itself and applies integer
comparisons at the 30% identity and 50% coverage boundaries. It records each
prefilter list's length and fails if any reaches the candidate limit. The
subsequent retrieval keeps the original search parameters: sensitivity 7.5,
300 prefilter candidates and an E-value ceiling of 10, selecting up to ten
neighbors by bitscore with target-ID ties.

Every selected replacement is additionally aligned to every protection sequence
with `--prefilter-mode 2`, and the worker verifies the reported alignment count
equals selected documents times protection sequences. MMseqs's similarly named
`--exhaustive-search` option is a profile-search workflow and is not used.
Any new violation expands the single global exclusion list and triggers another
fresh search, up to six passes; failure to converge stops the experiment rather
than reporting a partially checked result. The retrieval-direction alignments
are also checked because composition correction can make search orientations
choose different alignments.

The global search is still heuristic: lack of a discovered hit is not proof
that no possible local alignment crosses the rule. The all-pairs verification
checks MMseqs's chosen local alignments under its scoring model and reporting
threshold. The filter operates on emitted sequences/documents; exclusions do
not automatically propagate to every redesign sharing a backbone. It is not a
structural-homology filter, nor does this experiment retrain MarinFold.

## Conclusion

Pending the full run. The previous deletion-only score is not an estimate of
the refilled baseline. This experiment is prepared to make that comparison
without reading new eval-test contact scores.
