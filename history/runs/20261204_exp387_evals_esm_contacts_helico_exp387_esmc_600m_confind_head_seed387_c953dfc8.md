---
marinfold_run:
  user: bizon
  launched_at: '2026-12-04T18:43:01Z'
  experiment: exp387_evals_esm_contacts_helico
  kind: evals
  short_description: Frozen ESM-C 600M contact head trained on native ConFind
  wandb:
    url: https://wandb.ai/open-athena/MarinFold/runs/c953dfc8
    entity: open-athena
    project: MarinFold
    run_id: c953dfc8
    run_name: exp387-esmc-600m-confind-head-seed387-c953dfc8
  git_sha: b6ac2441f27e4982f92677a8fa65d89b87604d87
  iris_job_ids: []
---

# 2026-12-04 · exp387_evals_esm_contacts_helico · exp387-esmc-600m-confind-head-seed387-c953dfc8

**Launched:** 2026-12-04T18:43:01Z by bizon
**Kind:** evals
**Experiment:** exp387_evals_esm_contacts_helico
**W&B:** [exp387-esmc-600m-confind-head-seed387-c953dfc8](https://wandb.ai/open-athena/MarinFold/runs/c953dfc8)
**Git:** `b6ac2441`

## Description

Frozen ESM-C 600M contact head trained on native ConFind

## Detailed plan

Test whether ESM-C 600M's frozen attention features improve native-ConFind
precision over ESM2 under an otherwise matched small-head training recipe.
Use the same independent 256/64 PDB split and exact sampled pairs/labels;
fit 649 parameters for 2,000 AdamW steps and select by independent validation
BCE before evaluating the fixed 305 natural FoldBench proteins.

## Changes from previous runs

The backbone changes from ESM2 650M (660 attention channels) to ESM-C 600M
(648 channels), using Transformers 5.16.1 and pinned checkpoint revision
`5e366569e675ad5ae3512f66bf0b53ffe80ee83e`. Training data, sampled pairs,
optimizer settings, and checkpoint-selection criterion remain fixed.

## Notes

Local RTX A5000 run; no Iris job. Independent validation selects step 1500
(BCE 0.0343375). Optimization takes 2.15 seconds; feature extraction totals
13.73 GPU-seconds. Source hashes are recorded in exp387's
`data/code_provenance.json`; implementation changes were uncommitted at launch.

Figure 3 native-ConFind P@L/2 is 0.506642 [0.488880, 0.524613], a paired
+0.032043 [0.023398, 0.040469] over the ESM2 refit. Eval-val / eval-test:
0.490481 / 0.513953. Neff<10: 0.251808. No FoldBench-based model selection.
The ESM-C arm has not been evaluated through Helico.

Checkpoint and tokenizer:
`hf://buckets/open-athena/MarinFold/checkpoints/exp387-esmc-600m-confind-head-seed387-c953dfc8/step-1500/`.
