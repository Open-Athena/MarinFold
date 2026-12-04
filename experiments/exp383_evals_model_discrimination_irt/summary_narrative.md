# Model-discrimination IRT pilot

## Question and frozen collection
Can frozen respondent thresholds and positive slopes rank new tasks with fewer model probes?
Compare anchored 1PL with model-discrimination/transposed 2PL.
300 provisional MCQs, 16 model/provider routes, 77 source components.
Full-panel fitted references are estimates, not ground truth.
16,384-token requested completion allowance; no prompt shortening or answer resampling.

## Collection completed below budget
All 4,800 logical cells attempted in 5,032 physical requests, including 232 authorized retries.
Explicit transient failures only; up to eight attempts per cell, backoff capped at eight seconds.
Known charges $1.6062; unresolved reservations $4.1751; conservative total bound $5.7814.
No collector active and no further model calls scheduled.
Raw receipts and all ledgers archived privately and hash verified.

## Missingness remains visible
17 cells exhausted retries; 9 outputs truncated; 1 content-filtered; 1 unparseable HTTP200.
These remain missing, never invented zero correctness or retried completed answers.
All 5,032 captured physical-attempt timings and a separate attempt/policy audit are exported.
The strict JSON contract leaves five entire respondents without decoded outcomes: primary IRT unavailable.

## Explicit post-hoc parsing, not new calls
Whole-fence JSON decoding recovers 1,624 explicit answers without modifying native receipts.
4,666 decoded outcomes; 106 remaining format failures; 28 other missing outcomes.
Provisional-key agreement is 4,601/4,666 (98.61%), not independent biological correctness.
266/300 items have every observed answer agreeing with the key: severe ceiling effects.
Only 198 complete panels; partial-panel references also reflect missingness/uncertainty.

## Offline comparisons completed
30 repeated grouped 90/10 splits; 100 source-cluster bootstrap replicates; 77 source-deletion runs.
Random, ability-spanning and information-per-dollar probes at budgets 2, 4, 8 and 16.
Compare common full-bank references and unprobed-response Brier/log loss.
Preserve a separate strict format-as-zero sensitivity.
No universal model-2PL advantage: repeated 4-probe adaptive rank rho is 0.760 for 1PL versus 0.679 for model-2PL.
Complete-case correlations near one mostly separate a small error tail from a large tied ceiling.

## Minimal-output follow-up
New offline experiment: fixed greedy panels, random order and adaptive expected rank-variance reduction.
Every budget 0–16; 90% confidence targets: rank within ten percentile points, or q within 0.05.
Compare plug-in and local Laplace uncertainty; generate known-truth matched and shifted simulations.
No tested budget resolves rank to this target for 90% of real items, even at 16 outputs.
Low-query q confidence is often prior-driven; model-2PL bank-prior simulation stops at zero calls with 91.2% tolerance hits under matched generation, but only 3.4% under population shift.
No new model calls. Fitted parameter tables, per-fold fixed sets, curves and stopping summaries are saved.

## Mixed-outcome science follow-up
User authorized a $50 ceiling; provider dispatch ceiling $45 with unknown POST reservations retained.
33 provisionally eligible mixed-GLM-outcome tasks x 16 respondents = 528 episodes; seven source-record groups.
Common text-shell adapter preserves all 16 routes, including three without native tool-calling support.
Native tasks and graders unchanged; credential-free, denied-egress task/verifier containers.
No paid retries, answer repair, hidden prompt compaction or missing-to-zero conversion.
Paused after 66 episode intents / 62 terminal records; only 14 usable strict grades.
Known charges $0.415; conservative local bound $0.998. Owned sandboxes cleaned; no collector active.
Two missed shell-capability defects and heavy formatting/limit censoring block a calibration claim.
Keep the initial protocol/receipts immutable; no retries or broader parser/limits without an explicit amendment.

## Tool-capable science amendment
User authorized harness fixes and finishing within the original $50 total study ceiling.
31 validated task interfaces x 16 pinned routes = 496 fresh episodes; old shakedown scores stay separate.
13 native function-calling routes; three explicit text adapters support prose, multiple blocks and Python.
All 31 positive/negative controls and native/text sandbox tool-loop checks pass without paid inference.
Async deadlines/cancellation retain uncertain receipts; prior $0.998 exposure and original key baseline carry forward.
First paid wave is part of the final matrix; setup qualification never gates on answer correctness.

## Qualified workspace and final submission (v3)
V2 paid canary stopped after 16 cells: actual input placement and final JSON handoff still needed correction.
Worker input bytes now hash-verified and aliased into the real shell cwd BEFORE any model request.
Native submit_answer function and explicit text JSON submission channel deliver the answer value to unchanged graders.
All 31 live positive/negative controls and both tool/submission transports pass; no answer-key-aware repair.
496-cell v3 matrix stays separate; combined prior $1.423 exposure and original billing baseline remain charged.
Gate tests usable delivery, not correctness: valid wrong answers count as usable grades.

## API routing qualification (v4)
One provider advertised tool_choice but rejected the required enum; use standard auto with unchanged model/provider routes.
Public-data tool-schema probes: 12 HTTP 200 and one explicit upstream shared-pool 429; all costs/unknowns retained.
No task observations are inferred from these capability probes.
Retain byte-verified working-directory aliases, explicit submission channels and 31-task/16-route matrix.
Every prior qualification remains separate; combined prior $1.462 exposure stays within the single study cap.

## Completed science collection (v4)
496/496 terminal cells: 291 usable grades, 141 full passes, 150 graded non-passes, 205 explicitly missing.
48.45% full passes CONDITIONAL on usable grades; mean reward 0.5954. Not a bank-wide pass rate.
All 31 items show both observed verified outcomes, but GLM 29/30 and Sonnet 26/30 remain high on observed subsets.
Gemini Flash Lite and Qwen3.5-9B have zero usable grades; no complete panels or primary full-16-model IRT fit.
Gemma-27B never called the shell; missingness/compliance are model-dependent, not pure scientific difficulty.
Known science charges $11.492 including qualifications; shared-key-aware conservative bound <$17.16 of $50.
Three reviewed scheduler continuations retained all old intents and admitted only untouched cells; zero episode replays.
625 owned sandbox IDs verified terminal three times. Private archive uploaded/readback SHA verified; no active collector.

## Science IRT recalculation: observed-panel sensitivity
31 items / 291 binary grades / 14 observed respondents / 7 source groups; no new paid calls.
Unobserved model ordinals2/5 remain without parameters; original full16 primary fit still unavailable.
Exhaustive source-held-out folds (22-29 train / 2-9 test); all items tested once, no source leakage.
1PL versus respondent-discrimination 2PL; same identified Gaussian priors, not conventional item2PL.
Full-bank model/item tables plus joint local-Laplace intervals and100 source-bootstrap anchor fits.
Rank references reuse full-bank outcomes and are optimistic, not latent truth.

## Science IRT results and uncertainty
Full-bank rank agreement rho0.998; all14 discrimination intervals include1.
64-draw bank-matched adaptive rank rho:4queries0.812/0.819;8queries0.921/0.936 (1PL/model2PL).
Paired identical-unprobed-label Brier:4queries0.05533/0.05545;8queries0.03281/0.03268.
Model2PL-minus-1PL source-resample prediction ranges cross0; no robust superiority established.
Eight versus64 Laplace draws changes selectors and flips the apparent4-query method ordering.
Precise-rank confidence reached1/31 items for either model; panel-probability confidence0/31, even up to14queries.
Mean90% rank widths at14 are0.583/0.596 of the bank: high reference rho does not establish precise rank.
More variation helps coarse ordering, but missingness, tool compliance and seven small source groups remain limits.

## Prospective expansion:100 additional items
User approved100 new items from100 new source-record families, no overlap with original7.
Original31 anchors and64 correlated Laplace draws frozen BEFORE any expansion episode.
Probe1/2/4 respondent episodes (not individual HTTP turns); reserve Mistral/Haiku/GLM reference responses.
Primary: same-reference-label prediction errors against zero-query baseline, never reference-fed selectors.
13 respondents x100 plus20 preselected Sonnet audit episodes =1320planned;280cells explicitly not allocated.
Original50USD cap still includes all prior17.152USD conservative exposure;45USD dispatch guard.
All task/positive/negative/shell/input/submission/isolation checks and a delivery-only canary required.
Source-record diversity is not independently certified study-level/scientific/rights/training clearance.

## Expansion complete below the original cap
1320/1320 allocated episodes:920 grades,437 full passes,483 graded non-passes;400 unscored.
280 planned omissions remain separate; combined science bank131items/107record groups/1211grades.
6185 new physical intents/receipts; zero paid retries or started-cell replays.
Additional known API charges20.4937USD; conservative all-science-phase accounting41.5920USD including unknown reservations and shared-key floor.
2099 owned sandbox IDs terminal in three checks; no collector remains active.
Private archive268152208bytes, credential-scanned and readback hash verified.

## Independent-reference few-respondent results
Frozen original31 anchors,64 Laplace draws, adaptive-rank policy; same264 reserved grades across budgets and fits.
1PL Brier at0/1/2/4 episodes:.1384/.1282/.1262/.1252; simple respondent-mean baseline.1371.
Four-episode improvement.01322 (~9.6%); paired source-record resample delta range[-.02457,-.00102].
Model2PL at four:.12596; no observed predictive advantage.
Four1PL episodes average2.34 usable probe grades and24.3 HTTP requests: few respondents, not four API calls.
Modest practical predictive usefulness within this collection, not an independent-study or latent-truth guarantee.

## Rank precision remains unresolved
1PL reference-only median percentile discrepancy:16.8pp at zero,9.3pp at two,11.5pp at four episodes.
Four-episode p80 discrepancy24.1pp; >25pp errors12/97 at zero versus18/97 at four: not monotonic rank improvement.
Reference-only90% rank intervals average71.8pp wide; these are noisy estimates, not true difficulties.
Tercile agreement is prior/cutoff-sensitive: model2PL zero-query82.5% exceeds four-episode79.4%.
Secondary131-item fits never enter prospective selection; unobserved original respondents2/5 remain parameterless.
Source-record diversity does not certify study-level independence or scientific/rights/training clearance.

## Expanded131 refit: fixed1PL versus2PL panels
Retrospective five-fold source-group cross-validation;104-105train/26-27test;64Laplace anchor draws.
Same348 reserved reference grades at every budget and fit; fixed panels, shared1PL-panel control, adaptive/random sensitivities.
Fixed1PL Brier0/1/2/4:.1381/.1379/.1343/.1286; fixed2PL:.1381/.1388/.1340/.1290.
Four-attempt2PL-minus1PL range[-.00239,+.00342]; no established2PL advantage.
Second partition fixed four-attempt1PL/2PL:.1289/.1315; prior and partition/draw sensitivities retained.
This retrospective refit does not rewrite the earlier prospective original31-anchor validation.

## Fast computation does not remove respondent cost
Full131 fixed candidate prefixes match: ordinals10,6,8,15 (GPTmini/Qwen35B/DeepSeek/Nemotron).
Reusable calibrators plus science_difficulty.py: actual binary grades only, null means attempted but unavailable.
No API calls; cached posterior update~2ms after~1.9s design reconstruction, interpreter startup separate.
Four respondent attempts still average2.2usable grades and27-29HTTP requests, not four literal model calls.
Four-attempt posterior rank widths66.4/64.4pp, not true-difficulty precision or coverage certification.
Keep simpler1PL default; no additional paid inference, source clearance or merge.

## Interpretation and limits
Sparse calibration/replay machinery works, but the original MCQ bank is too easy for decisive rank discrimination.
Post-hoc parsing results are not a preregistered primary analysis; resamples are not independent fresh responses.
Gaussian-regularized MAP and conditional item intervals, not MCMC or full parameter uncertainty.
All items remain model-screened, not independently scientifically validated or rights-cleared.
No frozen BioTasks held-out inputs/outcomes used; no transfer claim to the qualified GRPO policy.
No further paid collection authorized automatically.
