---
marinfold_experiment:
  issue: 383
  title: 'exp: calibrate task difficulty with model-discrimination IRT'
  kind: evals
  branch: exp/383-model-discrimination-irt
---

# exp: calibrate task difficulty with model-discrimination IRT

**Issue:** [#383](https://github.com/Open-Athena/MarinFold/issues/383)

## Question

Can a reusable respondent panel rank new biology MCQs with substantially fewer
than 16 probes, using anchored 1PL or model-discrimination (transposed) 2PL?

## Status

**Collection and offline comparisons complete.** All **4,800 logical cells** were
attempted in **5,032 physical requests**, including **232 authorized retries**.
Known charges are **$1.606229741**; unresolved charge reservations total
**$4.175134720**, yielding a conservative **$5.781364461** bound. No collector
remains active and no more model calls are scheduled. There are 17 retry-exhausted
provider errors, nine truncated outputs, one content-filtered output and one
unparseable HTTP200 reply; these remain missing, not fabricated zeros.

The
retry-only amendment preserves the cohort, prompts, routes, decoding and all
original evidence. It permits up to eight attempts per cell, jittered exponential
backoff capped at eight seconds, and a short shared-dispatch cooldown on 429.
Only explicit 429 or 5xx error responses without completion choices may be
retried: successful outputs, wrong answers,
format failures, truncation and ambiguous POST outcomes are not resampled.
A separate attempt-indexed ledger imports the entire original spend, unresolved
reservations and billing baseline; it does not reset the $80 guard. Due retries
are prioritized over fresh backlog. See `retry_collect.py` and
`data/retry_policy.json`; 81 offline tests pass. The initial 429-only policy is
retained separately. After an explicit 521 gateway failure, a recorded amendment
extended the same bounds to 5xx error replies. Policy history and each attempt's
policy hash are retained, with no reset of attempts, charges or baseline.

**Preserved initial partial run:** there were
366/4,800 confirmed HTTP responses: 232 strict decoded outcomes, 132 strict format
failures and two provider errors. No pair was repeated. Known charges are
$0.096913038; unresolved charge reservations are $0.03145728, for a conservative
$0.128370318 total bound. The remaining 4,434 cells are unattempted. One reviewed
continuation skipped all earlier intents; its second upstream failure stopped
further execution. No generic process retry or non-429 response retry is authorized.

The approved key was found privately in a 600-permission dotfile. It permits finite per-key billing metadata, not management-
only account-wide credits; the collector uses the former plus its own $80 ledger.
The prelaunch budget-reader correction occurred before any physical intent;
the original unused campaign remains archived. No request was replayed. The
implementation passes 60 offline tests, Ruff and Pyrefly. See
`data/readiness.json`, `data/collection_protocol.json` and the private operator state.

## Hypothesis

Fit respondent thresholds and positive slopes on approximately 90% of a bank,
freeze them, then infer one difficulty per new item with sparse probes. Model
slopes may improve predictive performance and rank recovery over 1PL when
respondents differ in reliability across item difficulty. Failure of a
one-dimensional model is a possible outcome, not something to hide by dropping
inconvenient items after observing responses.

## Source and scientific limitations

The frozen gamma government-biology v3 projection contains 630 provisional,
model-screened MCQs. Its manifest, TaskSpec JSONL and option mapping were
hash-verified before selection. A deterministic identity-hash sample, seed 383,
selects **300 items**, spanning **77 source components**. Options and keys retain
gamma's frozen remapping; the selected key counts A/B/C/D are 85/71/73/71.
The longest selected prompt is 752 UTF-8 bytes. Selection does not inspect any
respondent outcome. The cohort bytes have SHA-256
`b441c3f4048b83a097b62f304cad023e836d40b05bc0348c0cbaa18c33f8ce9c`.

**These items are not independently scientifically validated or rights-cleared.**
The response variable is agreement with a provisional frozen key, not certified
biology correctness. Same-family model screening cannot establish correctness,
ambiguity-free distractors, conceptual uniqueness or independent references.
No question, reference, original task ID, source URL or raw response is committed
or published. No Stage 60 approval, training export or validated-exam claim is
made. Source-rights and domain-expert reviews remain separate gates.

The pre-existing BioTasks training/evaluation split is not an input to this
experiment. In particular, its frozen 50-task held-out set must not be read for
cohort selection, calibration, probing or debugging. Results here do not establish
transfer to tool-using BioTasks, the qualified GRPO scaffold or other task banks.

## Collection protocol

One direct, text-only, tool-free request for every item/respondent pair:
**300 × 16 = 4,800 planned physical requests**, not two full passes. This is a
new one-shot MCQ profile, not a claim to reproduce every detail of TaskForge's
Stage 50 shell-agent scaffold.

`panel_selection.json` records the 16 public model/provider selections and price
quotes. The frozen protocol additionally records advertised generation names,
provider model IDs, quantization, context allowances and pricing. This pins
advertised identities, not a cryptographic guarantee of third-party weights.
All 16 routes passed public metadata/capability checks. Live route attribution
is still unqualified until actual responses arrive.

Temperature is zero, top-p one, provider defaults govern reasoning, and the
completion allowance is **16,384 tokens on every respondent**. Returned reasoning
is kept privately; billing must include it. We do not perform a series of paid,
undersized-cap probes or shorten prompts to force completion. A high allowance
is not itself a charge for unused tokens. Profile changes after collection
starts require a separate explicit decision, not an automatic repair pass.

The receiver requires an attributed model/provider, token usage and one naturally
terminated JSON object containing only a single A/B/C/D choice. Duplicate keys,
fences, extra fields and non-JSON outputs are format failures. Decoded wrong
choices score zero; infrastructure, unknown, nonterminal and length-truncated
outcomes remain missing. Primary analysis also leaves format failures missing;
a separately labeled format-as-zero sensitivity measures that scoring choice.
There are no response-repair calls or automatic model/provider substitutions.

**Post-hoc parsing sensitivity:** initial responses revealed systematic Markdown
fences on several models. `normalize.py` therefore creates a separate explicit-
choice export, accepting only an entire fenced JSON object or entire bare A/B/C/D
letter, optionally with a trailing period. This was motivated by wrapper categories,
not keyed accuracy; it is **not the preregistered primary scorer**. It never searches
free-form reasoning, changes route/termination checks, invokes a model or modifies
original receipts/strict exports. A complete strict analysis may be unavailable
when a respondent has no strictly decoded calibration outcomes; report that rather
than silently treating wrapper-normalized results as primary.

### Spend and exactly-once intent

The dispatch ceiling is **$80**, inside the user's **$100 maximum**. It does not
promise that all 4,800 requests finish if consumption is unexpectedly high.
The experiment must stop rather than spend beyond its bound to fill the matrix.

An exclusive campaign lock prevents concurrent collectors. An fsynced SQLite
intent precedes every POST, with a unique item/model key and protocol digest.
Reservations include the entire advertised context at the maximum quoted input
or cache-write rate, the full completion allowance and fixed request fees.
Pending and crashed/unknown requests retain their reservations; missing costs
are never assumed zero. Known actual charges replace reservations, and shared-key
usage is an additional conservative budget floor. Provider prices/capabilities
are revalidated before dispatch; request-level maximum prices constrain routing.

A POST timeout is ambiguous, not an invitation to retry. A crash after receipt
but before ledger completion is reconciled from the saved result without a new
request. An intent with no saved result is left unresolved and never replayed.
Route, identity, infrastructure or missing-cost failures stop further dispatch;
already submitted requests finish and retain their evidence. There is no SDK
retry, physical retry or fallback route. This is at-most-one request per pair
within the campaign, not a claim that every intent reached a provider.

Per-call timing is captured during evaluation, including request wall time and
receipt-dump time. Remote GPU/model-load metadata is unknown, not invented.
`elapsed_seconds` includes provider queue/network latency, so it is not a pure
GPU-forward benchmark. The exporter uses fixed labels, anonymous ordinals and
numeric counters only; arbitrary provider exceptions/response text are not
redacted into public artifacts.

## Analysis

The identified models are:

- **1PL:** probability = sigmoid(theta_m − b_i).
- **Model-discrimination 2PL:** probability = sigmoid(a_m × (theta_m − b_i)),
  with positive respondent slopes a_m.

Thresholds sum to zero; log-slopes sum to zero (geometric mean slope one).
This fixes location/scale and nests 1PL at unit slopes. Fits are
**Gaussian-regularized MAP, not MCMC**: threshold SD 2, difficulty SD 2.5,
log-slope SD 0.35. These priors are prespecified, not fitted to held-out outcomes.
New-item posterior intervals use a proper scalar grid prior and condition on
the frozen respondent parameters. Source resampling separately varies calibration
fits; conditional intervals must not be presented as full parameter uncertainty.

For every split, respondent thresholds/slopes and prospective per-model costs
are learned **only from the calibration partition**. New-item probing can see
only its already attempted responses. Compare random, ability-spanning and
posterior-expected-Fisher-information-per-dollar selection at budgets 2/4/8/16.
A missing response consumes a probe without supplying a label. Compare a
Beta-smoothed raw failure-fraction rank baseline on the same selected probes.

Primary comparisons include held-out, **unprobed respondent-response** Brier
score/log loss, and tie-aware rank recovery against common full-bank reference
fits. Report both common 1PL and common model-2PL references so the estimators
are not judged solely against different self-defined targets. Conditional
within-model full-panel recovery is also reported, but perfect recovery at the
full budget is an implementation check, not evidence of predictive accuracy.
No-observation reference items are excluded from rank comparisons; complete-panel
and partial-coverage results are separately counted/reported. Student-band
agreement uses OpenRouter Qwen3.5-9B (ordinal 5) as a **MCQ-only proxy**, with
success-probability cutoffs 0.2/0.8, not the qualified GRPO policy's ability.

For a common complete panel, 1PL ranks depend only on the total correct count.
The fixed-slope model-2PL ranks use weighted correct counts. We therefore need
response thinning/differing panels and unprobed-response prediction to test
whether anchoring actually saves calls. Full-panel reference fits are not ground
truth, and reuse of probed responses makes rank agreement optimistic.

### Source resampling

Whole source components join shared page URLs, identical archived page bytes,
and exact passage hashes, including aliases/versions. This does not prove the
absence of semantic duplicates. Approximately 10% of items are held out by
whole components, so exact fold sizes vary.

- **Repeated grouped 90/10 splits:** paired splits/seeds across fits and policies.
- **Source-cluster bootstrap:** resample whole components with replacement;
  all copies of an original source stay on one side of a split. This varies
  both the sampled bank and split. Full-bank reference fits stay fixed as
  evaluation comparators, never probe inputs.
- **Leave-source-out jackknife:** rerun the split/fitting/probing functional after
  deleting each original source. These are deletion-sensitivity estimates, not
  automatically calibrated jackknife confidence intervals.

None of these resamples creates independent new model responses or measures
fresh-response randomness. Missingness, ceiling effects, provider failures,
item ambiguity, guessing floors and respondent-family correlations can invalidate
simple IRT interpretations and must remain visible.

## Minimal-output / expected-error follow-up

The initial efficiency experiment is specified and reported in
[PROBE_EFFICIENCY.md](PROBE_EFFICIENCY.md). It exports explicit fitted model/item
parameters, compares fixed and adaptive query sets at **every budget 0–16**, and
uses posterior-confidence stopping for two distinct targets: rank within 0.10
normalized-rank units (ten percentile points), or panel-average success probability within 0.05, each at 90%
posterior probability. Local Laplace anchor uncertainty is compared with plug-in
parameters; known-truth simulations separately measure error/coverage.

Both initial offline runs completed without new provider calls. No tested budget
up to 16 achieves the rank-confidence target for 90% of items. The much easier
probability target can be attained with few or even zero queries under a
bank-matched prior, but shifted-population simulations expose severe prior-driven
overconfidence. These are exploratory, ceiling-limited results, not a universal
minimal panel or real latent-truth coverage guarantee. Full per-fold fixed sets,
error curves and stopping/coverage denominators are saved in
`data/probe_efficiency_{laplace,plugin}_v1/`.

## Mixed-outcome computational science follow-up

[SCIENCE_PILOT.md](SCIENCE_PILOT.md) records the newly authorized **$50-ceiling**
follow-up: 33 hash-verified mixed-GLM-outcome tasks × the same 16 respondents
(528 episodes), seven source-record groups, with task defects/submission failures
excluded before collection. This uses one common text-shell interface in isolated
credential-free containers; tasks, resources and native graders remain unchanged.
The initial shakedown is now **paused**: 66 episode intents, 62 terminal records,
only 14 usable strict grades, **$0.415 known charges / $0.998 conservative bound**.
Formatting/limit censoring and two missed task-interface defects prevent a valid
aggregate difficulty conclusion. No collector remains active and no cells were
replayed. See the protocol's current-state section before any continuation.
It is a different format from MCQs. Per-POST intent/reservation accounting, a $45
dispatch ceiling, explicit missing/limit labels, no paid retries, and private raw
evidence are mandatory. See the protocol for the pinned native runtime and
no-inference security/control checks. This is not training/scientific clearance.

## Tool-capable science amendment (v2)

The user authorized fixing the harness and finishing under the same total budget.
[SCIENCE_TOOLS_V2.md](SCIENCE_TOOLS_V2.md) freezes **31 tasks × 16 routes = 496
new episodes**, separate from the shakedown. Thirteen routes use native function
calling; three use a tested prose/multi-block/Python text adapter. Every task's
positive/negative controls and both live tool-loop transports pass before paid
dispatch. Async cancellation preserves unknown receipts; the original billing
baseline and the full shakedown exposure are carried into the $45 dispatch guard.
No old scores are overwritten or combined with the revised protocol.

## Qualified workspace/submission run (v3)

The v2 paid canary exposed root-mounted inputs versus shell-cwd placement and
strict final-message delivery problems. It was stopped after 16 cells; its
$0.425 conservative incremental exposure remains charged. The final amendment,
[SCIENCE_TOOLS_V3.md](SCIENCE_TOOLS_V3.md), adds byte-verified cwd aliases for
solver inputs and explicit answer-submission channels, without changing tasks,
input bytes, grader values or tolerances. Every task/control and both tool plus
submission transports pass live qualification. The 496-cell v3 matrix is separate
from both superseded qualification phases; **all prior $1.423 conservative
exposure is carried into the original study budget**.

## API-routing-qualified run (v4)

[SCIENCE_TOOLS_V4.md](SCIENCE_TOOLS_V4.md) records the final routing correction:
use standard native `tool_choice=auto` because one pinned route rejects the
`required` enum despite advertising the parameter. All 13 native routes pass a
real public-data routing probe (12 HTTP 200; one explicit upstream shared-pool
429), with costs reserved and counted separately from task observations. The
verified workspace and submission-channel fixes are retained. The 496-episode
matrix is separate from all earlier qualifications, whose full exposure remains
charged to the same study ceiling.

**V4 collection is complete:** all **496 cells** have terminal dispositions,
with **291 usable grades (141 full passes, 150 graded non-passes)** and
**205 explicitly unscored/missing** outcomes. The conditional full-pass fraction
is 48.45%; it is not an unbiased bank-wide pass rate or a cross-MCQ comparison.
All 31 items have both verified full-pass and verified non-pass observations.
Prior GLM outcome bands do not establish comparable difficulty under this harness;
GLM scored 29/30 and Sonnet 26/30 on their usable subsets.

Two models (ordinals 2 and 5: Gemini Flash Lite and Qwen3.5-9B) have **no usable
grades**, and no item has a complete 16-model panel. Provider errors dominate
these two respondents; conditional rates otherwise use different observed subsets.
Gemma-27B never invoked the shell and had 0/27 graded full passes. These outcomes
mix agent/tool compliance, operational availability and scientific computation;
**a clean full-16-respondent IRT calibration remains unavailable**. No missing
value is converted to a verifier zero or silently dropped respondent.

Total known charges including all qualifications: **$11.491830535**. Current
shared-key-aware accounting plus all unknown reservations is **<$17.16**, below
$50. Three reviewed continuations scheduled only untouched cells after controller
interruptions/an upstream error envelope; no started episode was replayed and
no core transport/task/budget was changed. All **625 recorded owned sandboxes**
were verified terminal three times; no collector remains active.

See `data/science_tools_v4/{report.json,model_outcomes.csv,item_outcomes.csv,
full_panel_irt_unavailable.json}` and the per-episode/per-POST timing exports.

![Science outcomes and missingness](plots/science_tools_v4_outcomes.png)

## Science-item IRT recalculation (offline)

[SCIENCE_IRT.md](SCIENCE_IRT.md) reruns both models on the **14 observed
respondents**, explicitly excluding unobserved ordinals 2/5 without inventing
parameters. The original full-16 unavailability marker remains. Seven exhaustive
source-held-out folds, all 0–14 query budgets, calibration-only fixed/adaptive
selectors, plug-in and 8/64-draw local Laplace, paired unprobed-response scoring,
and source resampling require **no new paid calls**.

The two full-bank rankings agree at rho **0.998**; all 14 marginal discrimination
intervals include 1. In the 64-draw bank-matched adaptive check, four-query rank
agreement against the optimistic shared reference is **0.812/0.819**, and
eight-query agreement **0.921/0.936** (1PL/model2PL). Paired Brier differences
are tiny with source-resample ranges crossing zero. Eight-draw selector noise
changes the four-query ordering, so neither model has a robust demonstrated
advantage. Only **1/31 items** meets the previous precise-rank confidence target
at any budget up to 14; **0/31** meets the ±0.05 panel-probability target.

The harder bank helps coarse ordering, but 31 items/seven sources, heterogeneous
missingness and polarized respondent success still prevent precise minimal-panel
or general 2PL-superiority claims. See the protocol/table exports in
`data/science_irt_v1/` and `data/science_irt_anchors64_v1/`.

![Science sparse IRT](plots/science_irt_sparse.png)
![Science respondent discrimination](plots/science_irt_slopes.png)

## Prospective 100-item expansion

The user approved **100 more items**. [SCIENCE_EXPANSION100.md](SCIENCE_EXPANSION100.md)
freezes one item from each of100 new source-record families, without overlap with
the original seven; study-level independence remains unqualified. Original31
calibration anchors and a reserved-reference analysis plan are frozen before any
new episode. Test practical1/2/4-respondent-episode estimates using independent
reference predictions, not only optimistic shared-response rank correlations.

The original **$50 total cap** remains:13 observed respondents x100 plus Sonnet
on a preselected20-item audit = **1,320 planned episodes**, with original16 ordinals
and280 explicitly not-allocated cells. Original ordinals2/5 remain unobserved;
Sonnet's80 planned omissions are not failures. Approximate incremental historical
cost projection$21, not a guarantee; all prior exposure and outstanding requests
count against the same$45 dispatch guard. Tasks/controls, separate-verifier
compatibility and live input/shell/submission isolation must pass before paid
admission. No task/grader/tolerance changes or old-cell replay.

**Expansion and prospective analysis complete.** All1,320 allocated episodes
processed:920 usable grades (437 full passes/483 non-passes),400 unscored;280
planned omissions remain separate. Combined science bank:131 items/107 source-
record groups/1,211 grades. All2,099 owned sandbox IDs terminal in three checks;
no collector or further paid work. Additional known charges$20.4937; conservative
all-science-phase accounting **$41.5920**, including unknowns/shared-key floor.

On the same264 independently reserved reference grades, frozen-anchor adaptive
1PL Brier is **.1384 at zero, .1282 at one, .1262 at two and .1252 at four respondent
episodes** (~9.6% reduction at four; paired record-resample delta range
`[-.0246,-.0010]`). Model2PL is slightly worse by point estimate, not an established
advantage. Four1PL episodes average2.34 usable probe grades and24.3 HTTP requests:
this is few respondents, not four API calls. Reference-only rank intervals remain
very broad and large rank discrepancies do not improve monotonically. Evidence
supports modest predictive usefulness, not precise true difficulty certification.

Final data: `data/science_expansion100_v1/`; prospective metrics and separate
secondary full131 parameters: `data/science_expansion100_analysis_v1/`. Details,
recovery records and limits: [SCIENCE_EXPANSION100.md](SCIENCE_EXPANSION100.md).
Previous collection/IRT outputs remain unchanged and separable; no new scientific/
training clearance or automatic further expansion/merge.

## Expanded-bank refit: small 1PL versus 2PL panels

[SCIENCE_REFIT131.md](SCIENCE_REFIT131.md) reports the requested **retrospective**
refit on131 science items: five source-group folds, calibration104–105/test26–27,
64 correlated local-Laplace draws, same348 reserved reference grades at all budgets.
Both fixed panels and a shared1PL-panel control are evaluated; a second partition
and diffuse prior are retained. This does not replace the prospective study above.

Fixed-panel Brier at0/1/2/4 attempts: **1PL .1381/.1379/.1343/.1286**, versus
**2PL .1381/.1388/.1340/.1290**. Four-attempt 2PL-minus1PL source-resample range
`[-.00239,+.00342]`: no established gain. Both full-bank candidate panels begin
with model ordinals10,6,8,15. Prefer the simpler1PL baseline for now.

Reusable calibrators and `science_difficulty.py` supply model-conditional estimates
from actual verified grades, with no model/API calls. Updates take~2ms after~1.9s
design construction; getting four respondent outcomes still averaged27–29 HTTP
requests and only~2.2 usable grades. Rank precision/coverage remain unqualified.
Outputs: `data/science_refit131_v1/` and `data/science_refit131_seed38305_v1/`.

## Reproduction

See [RUNBOOK.md](RUNBOOK.md). Collection, analysis and plotting are separate
entry points. Private sources, receipts, keys and SQLite files remain outside
git; only ordinal/counter exports may be reviewed for publication. The pinned
`uv.lock` reproduces the lightweight CPU/HTTP environment; no training stack
or GPU allocation is needed.

## Results

The initial partial run remains under `data/partial_20261201/`; final exports are
under `data/final_20261201/`. `data/timings.csv` contains all **5,032 physical
attempt timings**, not just selected successful replies. Native receipts and the
SQLite/cohort state were archived privately and hash-verified; their location
remains in private operator state. The archive is 7,905,729 bytes, SHA-256
`b6c0683529da8937f6b284504735a97ef85e4625a4370f749c1004bff38b4051`.

Strict scoring produces **3,042 decoded outcomes and 1,730 format failures**.
Five respondents have no strict decoded outcomes, so the strict primary IRT fit
is unavailable rather than a pretend prior-only calibration; see
`data/strict_primary_unavailable.json`.

Post-hoc whole-fence decoding recovers **1,624** explicit answers with no new
model calls. Its matrix has **4,666 decoded outcomes**, 106 remaining format
failures and the 28 other missing outcomes above. Agreement with provisional
keys is **4,601/4,666 (98.61%)**, not independent biological correctness.
There are **198 complete panels**; **266/300 items have all observed answers
agreeing with the key**, indicating a severe ceiling. This is a weak bank for
measuring broad task-difficulty ordering or model-specific slopes.

Offline analyses completed: 30 repeated source-grouped splits, 100 source-cluster
bootstrap replicates, 77 source-deletion jackknife runs, and a 30-split strict
format-as-zero sensitivity. No additional model calls were made. CSVs retain
replicate metrics/instruments, paired contrasts and descriptive percentile
ranges. These are resample ranges, not new-response confidence intervals.

### Illustrative repeated-split results (post-hoc parsing)

Means over the 30 paired splits using information-per-dollar probing. Rank is
against a **shared full-bank model-2PL fitted reference**, not ground truth.
Brier uses only unprobed responses; smaller is better.

| Probes | 1PL rank rho, available panels | Model-2PL rank rho, available panels | 1PL Brier | Model-2PL Brier |
| --- | ---: | ---: | ---: | ---: |
| 2 | 0.697 | 0.655 | 0.0461 | 0.0363 |
| 4 | 0.760 | 0.679 | 0.0228 | 0.0325 |
| 8 | 0.937 | 0.916 | 0.0125 | 0.0371 |

Complete-panel rank correlations are much higher (about 0.98 with two probes and
about 1.00 with four), but mostly distinguish a small error tail from a large tied
ceiling. Partial-panel rank differences also reflect reference uncertainty and
missingness. Do not promote near-perfect complete-case agreement as a general
IRT/probe-savings result. The bootstrap/sensitivity outputs are separate; no
universal model-2PL improvement is established.

![Repeated grouped splits](plots/posthoc_repeated.png)

![Source bootstrap](plots/posthoc_bootstrap.png)

## Conclusion

The single-panel study is complete well below $100, with an auditable retry-
inclusive cost bound below $6. Bounded retries overcame most upstream refusals
without resampling completed answers. The pipeline can replay anchored sparse
calibration and grouped uncertainty analyses without new paid calls.

**This bank does not establish a general model-discrimination-2PL advantage.**
It is extremely easy for this panel, the original format contract is unusable for
five respondents, and the informative parsing results are explicitly post-hoc.
A harder/reviewed bank or weaker respondents would be needed for a more decisive
rank-calibration study, but no additional paid run is automatically authorized.
Scientific validation and rights clearance remain separate training/release gates.
