## Mochi-SFT: the matched 20-protein experiment

Exact var_core task and anonymous sequences from Sergey's PR #392. Three independent Mochi sessions per protein. No other model was rerun.

Mochi-SFT has lower observed mean precision than all five archived general-purpose LLMs on all four headline metrics. This ordering holds for all three Mochi summaries.

Requiring a completed agent session, Mochi-SFT scores 0.0317 P@L/5 and 0.0232 P@L/2 against native-only contacts, and 0.0732 / 0.0622 against full ConFind. Averaging available nonempty files within each protein gives 0.0390 / 0.0317 native and 0.0990 / 0.0895 full. Claude Fable 5.2's archived scores are 0.3026 / 0.2317 native and 0.4626 / 0.4019 full.

## What the comparison controls

Same task prompt, amino-acid sequences, requested pairs and two frozen ConFind truths. P@L/5 and P@L/2 use full sequence length and resolved candidates.

Python and file tools are available in isolated networkless containers. The task allows recalled fold knowledge. Provider system prompts, agent harnesses and compute budgets differ.

## Completion and uncertainty

42/60 sessions completed. 49/60 saved nonempty predictions, covering all 20/20 proteins. Failed sessions count as zero in the primary analysis. Saved-file sensitivity, including failed sessions: native P@L/5 0.0341, P@L/2 0.0269; full 0.0835 and 0.0746.

Means weight all 20 proteins equally after averaging repeats. Intervals use 20,000 paired protein-bootstrap samples; they do not capture all session variability.

## Validation and reproducibility

All 2,448 precision scores from 204 archived baseline sessions reproduce exactly to published precision. Every Mochi prompt, tokenized request, seed and advertised checkpoint identity was audited.

The original exp389 scorer reproduces all 588 precision values from the 49 nonempty Mochi files exactly at full precision.

CSV inputs, figure scripts, raw requests/responses, tool transcripts, generated files and timings are preserved. Regenerate the analysis without model inference. Experiment issue #393 remains open for human review.
