# Frontier reasoning on FoldBench

## Question and controlled input

Can frontier language models infer protein contacts from sequence alone?
GPT-6.2 Astra and Claude Fable 5.2 receive identical anonymous sequences.
No tools, browsing, retrieval, Python execution, MSA, target identifiers or structures.
The prompt and API both forbid tools; requests and responses are preserved.

## Pilot result: contact accuracy, not 3D folding

Eight proteins: six natural eval-val and two eval-denovo designs.
Natural all-range R-precision: GPT 0.090, Claude 0.075, MarinFold exp277 0.454.
Design all-range R-precision: GPT 0.183, Claude 0.131, MarinFold exp277 0.608.
Same published candidate pairs and exp89 metric implementation for every model.
MarinFold exp277 is the contact source used by Helico in exp311.
This is a small length-stratified pilot; it is not a full-benchmark estimate.

## Completeness and spending

Sixteen paid generations cost $7.80 of the $25 pilot limit.
GPT supplied usable predictions on 8/8 proteins; Claude on 6/8.
Two Claude requests spent all 32,768 tokens reasoning and returned no prediction.
These failures count as zero. Invalid/duplicate pairs are audited and removed.
Seven gateway credit rejections were recovered before paid inference.
Service failures are separated from model errors and cannot create an accuracy gap.

## Second round and limits on interpretation

The next round has 108 disjoint targets and an independently authorized $100 cap.
Both models receive a larger 65,536-token ceiling; rounds are reported separately.
The runner pauses if account credit cannot cover its next paired reservation.
Unknown frontier training data prevents a contamination-free generalization claim.
One frontier response and 100-rollout MarinFold are different compute recipes.
Contact scores do not establish full 3D folding ability; Helico decoding is a separate arm.
