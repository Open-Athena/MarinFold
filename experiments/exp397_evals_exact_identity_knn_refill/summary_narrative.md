# Summary slides — exp: exact-identity filtering and refilled full-corpus sequence KNN

<!-- Feeds plots/summary.pdf via build_summary.py.
     One `## ` heading per slide; body text becomes the slide.
     Keep this current as the experiment progresses. -->

## What we're doing

How well does sequence KNN perform when the full 232,090,905-document training corpus is screened using counted alignment identity, including the actual ProteinMPNN sequences, and neighbor lists are refilled after filtering?

## Why

The earlier deletion-only audit overstates the loss caused by identity filtering because it removes voters without replacements. Broad remote homologs may retain substantial contact signal after exact filtering.

## Results so far

Implementation ready; production execution awaits working CoreWeave storage credentials.

570 archived validation scores reproduced exactly within 1e-14.
End-to-end local test covers all four sources, global filtering, refill,
all-pairs neighbor verification and contact recovery.

The large corpus has not been read and no full-corpus result is available.

## Frozen design

232,090,905 retained documents; all native and ProteinMPNN sequence arms.
1,844 distinct protection sequences; one global document exclusion list.
Counted identity >=30%, with either sequence's alignment span covering >=50%.
Fresh search after exclusion; up to ten replacement neighbors per query.
Every selected replacement checked against all protection sequences, with no prefilter.

95 natural validation proteins. Fixed native/full contacts and P@L, P@L/2, P@L/5.
Paired protein bootstrap intervals; no new eval-test contact scores.

## Execution and limits

48 CPUs, 128 GB RAM, 900 GB scratch, batch priority on cw-us-east-02a.
Reuse 61.17 GB of sequence caches beside the source corpus; no bulk regional copy.

Global search remains heuristic. Every selected neighbor receives an all-pairs check.
Filtering acts on emitted sequences; it does not exclude every shared backbone.
The result will measure retrieval after filtering, not retraining MarinFold.
