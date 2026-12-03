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


## Coatl-1: native structure generation

Pinned Recension/Coatl-1 revision f479fd5e; 2.89B parameters, bf16 on one RTX A5000.
Same 55 proteins; anonymous full sequences, no tools, lookup or external predictors.
54 complete native outputs; the unsupported-X design fails and remains a zero.
Natural pilot TM-score: Coatl 0.240 versus confidence-selected MarinFold+Helico 0.697 (n=6).
Natural expansion TM-score: Coatl 0.241 versus MarinFold+Helico 0.742 (n=31).
Nine incompatible legacy CA references are excluded for both expanded 3D models.
All 55 proteins remain in contact scoring. No frontier 3D expansion was run.

## Coatl-1: top-L/2 contacts from native output

Rank Coatl's native output by shortest reconstructed pseudo-CB distance.
Same actual observed CB8 truth and resolved candidate pairs; sequence separation at least six.
Natural pilot precision at L/2: Coatl 0.189 versus MarinFold 0.649 (n=6).
Natural expansion: Coatl 0.115 versus MarinFold 0.691 (n=40); long-range 0.050 versus 0.610.
Design expansion: Coatl 0.199 versus MarinFold 0.853 (n=7).
Canonical-amino-acid design sensitivity: Coatl 0.232 versus MarinFold 0.828 (n=6).
Native packing truth, other cutoffs and descriptive length strata are reported separately.

## Coatl-1: auxiliary contact-list prompting

All 110 requests complete: 15 usable lists; 0 fill the requested valid-pair budget.
Separate CB8/native prompts; no coordinates supplied; one completion per target/definition.
4,096-token reasoning cap reached on 107/110 requests; 15 outputs reach the final-token limit.
Natural expansion CB8 P@L/2: strict 0.0013, permissive 0.0025, MarinFold 0.6911.
These values count missing slots as wrong. Permissive final-text extraction is post-hoc and adds no inference.
This transfers the frontier prompt; it is not an optimized Coatl prompt or reasoning budget.
All 165 Coatl requests pass integrity/timing checks; all 137 usable frontier contact lists remain unchanged.

## Coatl-1: interpretation limits

Recension's 30-target, 50–100-residue FoldingBench differs from our FoldBench.
The documented decoder reconstructs fixed-bond backbones from native 10-degree angle bins.
Scorer-only reference-angle reconstruction: unrounded TM about 1.000 on 38- and 761-residue controls.
Rounding those reference angles gives TM 0.650 and 0.338: diagnostic, not an upper bound.
No reference angles enter inference or repair. This is not a reproduction of Recension's full pipeline.
One Coatl sample is not compute matched to MarinFold's frozen 100-rollout/resample recipe.
Training exposure remains unverified; no additional OpenRouter charges are incurred.
