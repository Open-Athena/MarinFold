# Frontier reasoning on FoldBench

## Question and controlled input

Can frontier language models predict contacts or a 3D fold from sequence alone?
GPT-6.2 Astra and Claude Fable 5.2 receive the same anonymous full sequences.
No tools, browsing, retrieval, Python execution, MSA, identifiers or structures.
The prompt and API both forbid tools; raw requests and responses are preserved.
Natural eval-val and designed eval-denovo targets are always reported separately.

## More favorable setting: conventional Cβ8 contacts

Same eight pilot proteins: six natural and two designs; 16/16 usable outputs.
Definition: Cβ within 8 Å, Cα for glycine, sequence separation at least six.
Natural precision at L: GPT 0.216, Claude 0.342, MarinFold exp277 0.512.
Natural R-precision: GPT 0.161, Claude 0.215, MarinFold exp277 0.349.
The original native-prompt outputs score 0.179 / 0.193 precision at L on CB8 truth.
Both the contact definition and token ceiling changed, so this is not a single-factor ablation.

## Direct Cα structures: natural-protein results

Natural TM-score: GPT 0.327, Claude 0.223, MarinFold+Helico confidence sweep 0.697.
Natural GDT-TS: GPT 0.059, Claude 0.047, MarinFold+Helico confidence sweep 0.423.
All metrics use exp311's pinned scorer and verified matching reference atoms.
GDT uses one global Kabsch fit; TM-score uses structural alignment.
Cα-only lDDT is diagnostic and is not compared with stored all-atom lDDT.
Helico's frozen input uses parsed reference-chain residues; frontier input includes unresolved positions.

## Direct structures: completeness and designs

GPT: eight usable traces; two are prefixes of 296/297 and 741/761 residues.
Prefix row i remains residue i; missing reference residues receive no accuracy credit.
Claude: six complete traces; two requests consume all 65,536 tokens reasoning.
Those failures count as zero. No coordinate repair or model follow-up is used.
Design TM-score: GPT 0.474, Claude 0.570, confidence-selected MarinFold+Helico 0.953.
Best individual frontier example: Claude 0.739 on design 8oys_A; reference 0.941.
All 16 target/model overlays are included, not only favorable examples.

## Original native-contact results and costs

Original 32k pilot: natural R-precision GPT 0.090, Claude 0.075, MarinFold 0.454.
Native 65k follow-up, eight targets: natural R-precision 0.101 / 0.122 / 0.385.
Original pilot cost $7.80; resumed native follow-up cost $8.09.
Cβ8 pilot cost $10.20; direct-structure pilot cost $14.18.
The authorized follow-up budget is shared across all post-pilot arms: $100 total.
Timing records are API wall times; pure model inference time is unavailable.

## Larger Cβ8 round: 47 paired proteins

Completed 40 natural proteins and seven designs in the frozen hash order.
Same Cβ8 prompt, routes, high reasoning and 65k ceiling as the pilot.
Natural precision at L: GPT 0.153, Claude 0.265, MarinFold exp277 0.558.
Natural R-precision: GPT 0.118, Claude 0.177, MarinFold exp277 0.398.
Design precision at L: GPT 0.372, Claude 0.359, MarinFold exp277 0.715.
GPT 47/47 usable; Claude 44/47. Three Claude token-limit failures count as zero.
60 eligible expansion targets remain unmeasured; 7pv5_A was excluded before inference.

## Final accounting and interpretation

All follow-up stages: $90.058764 known charges plus $5.307176 reserved for unknown billing.
Conservative total $95.365940 is below the shared $100 cap; no requests remain outstanding.
The next frozen pair requires $5.304560, exceeding the $4.634060 remaining allowance.
Initial pilot cost $7.798878 is in its separate $25 budget pool.
All 158 canonical requests pass the frozen-payload, no-tools and target-split audit.
Cβ8 is more favorable to frontier models, while MarinFold leads the matched comparisons.
Unknown training exposure and different inference recipes prevent contamination-free or equal-compute claims.
