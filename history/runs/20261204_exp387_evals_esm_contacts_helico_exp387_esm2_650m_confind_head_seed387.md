---
marinfold_run:
  user: bizon
  launched_at: '2026-12-04T15:00:51Z'
  experiment: exp387_evals_esm_contacts_helico
  kind: evals
  short_description: Frozen ESM2-650M logistic head fitted to native ConFind contacts
  wandb:
    url: https://wandb.ai/open-athena/MarinFold/runs/1eti9zgt
    entity: open-athena
    project: MarinFold
    run_id: 1eti9zgt
    run_name: exp387-esm2-650m-confind-head-seed387
  git_sha: 45de96d2817cf147758f0606edd293e45ed36e60
  iris_job_ids: []
---

# 2026-12-04 · exp387_evals_esm_contacts_helico · exp387-esm2-650m-confind-head-seed387

**Launched:** 2026-12-04T15:00:51Z by bizon
**Kind:** evals
**Experiment:** exp387_evals_esm_contacts_helico
**W&B:** [exp387-esm2-650m-confind-head-seed387](https://wandb.ai/open-athena/MarinFold/runs/1eti9zgt)
**Git:** `45de96d2`

## Description

Frozen ESM2-650M logistic head fitted to native ConFind contacts

## Detailed plan

Fit a new 661-parameter logistic contact head on a frozen ESM2-650M backbone.
Use native-amino-acid ConFind degree >0.001 labels from 256 curated PDB proteins
and select the checkpoint on 64 separate validation proteins. Exclude FoldBench
entries, shared RCSB 40% sequence clusters, and additional MMseqs homologs.
Then compare released and refitted heads through the same Helico checkpoint on
the blog's 305 natural proteins, always providing exactly floor(L/2) contacts.

## Changes from previous runs

This is the first ESM attention-head refit in this experiment. Backbone weights
are unchanged; only a fresh linear readout and its training-only normalization
statistics differ from the released head.

## Notes

Completed 2,000 AdamW steps; independent validation BCE selects step 200
(0.0369274). The optimization loop takes 2.21 seconds on the local RTX A5000;
cached feature extraction over the 320 proteins totals 13.94 seconds of GPU
inference, excluding model loading and serialization. No FoldBench metric selects
the head. Source was developed from the recorded base SHA and first committed
as `885bf25be172b98ee260ae662e907fdab1b09ffd`.

Selected head and tokenizer:
`hf://buckets/open-athena/MarinFold/checkpoints/exp387-esm2-650m-confind-head-seed387/step-200/`.
The experiment README and `data/training_result.json` hold the full results.
