# Summary slides — exp: exact-identity filtering and refilled full-corpus sequence KNN

<!-- Feeds plots/summary.pdf via build_summary.py.
     One `## ` heading per slide; body text becomes the slide.
     Keep this current as the experiment progresses. -->

## What we're doing

How well does sequence KNN perform when the full 232,090,905-document training corpus is screened using counted alignment identity, including the actual ProteinMPNN sequences, and neighbor lists are refilled after filtering?

## Why

The earlier deletion-only audit overstates the loss caused by identity filtering because it removes voters without replacements. Broad remote homologs may retain substantial contact signal after exact filtering.

## Results so far

_(Fill in as results come in.)_
