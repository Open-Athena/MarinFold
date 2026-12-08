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

_(Fill in after the run completes.)_

## Conclusion

_(Fill in after results are in.)_
