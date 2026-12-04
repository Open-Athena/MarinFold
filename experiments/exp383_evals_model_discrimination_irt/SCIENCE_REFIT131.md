# Expanded-bank 1PL versus model-discrimination 2PL refit

## Question and design

User-requested offline refit: can the larger science bank support fast difficulty
estimates with a small respondent panel, and does 2PL improve on 1PL?

Use the completed **131 items / 107 source-record groups / 1,211 binary grades**.
Retain the original 16-model roster: 14 observed respondents have parameters;
original ordinals2/5 remain unobserved, never invented prior-only respondents.
No new inference, task changes, retries, reference repairs or missing-to-zero.

This is a **new retrospective grouped cross-validation analysis**, not a rewrite
of the prospective100-item experiment with original31-item frozen anchors. The
full131 calibrator is for subsequent items, not in-sample quality certification.

- Identical identified Gaussian-MAP models: `sigmoid(a_m*(theta_m-b_i))`.
  This is **respondent/model discrimination**, not the usual item-slope 2PL.
  1PL fixes `a_m=1`; 2PL learns positive slopes. Existing priors remain fixed:
  theta SD2, item SD2.5, log-slope SD.35, centered theta/log-slopes.
- Five source-group folds, seed38304:104–105 calibration items,26–27 test items.
  Every item is tested once; no source group crosses its train/test partition.
  Reference grades from *training* sources may calibrate the instrument; reference
  outcomes on *test* items never enter probe selection or item conditioning.
- Relearn respondent parameters, bank prior, availability, percentile map and fixed
  panels using each fold's calibration data only.64 correlated marginal respondent
  draws from the full-Hessian local Laplace approximation; no arbitrary jitter.
- Probe candidates remain ordinals `0,1,3,4,6,8,9,10,13,15`. Reserve `7,11,14` for
  prediction scoring; ordinal12 stays outside probe selection. The **same348
  observed reserved labels** are scored at every budget/method/policy.
- Primary fixed greedy information panels at0/1/2/4 respondent-episode attempts;
  eight secondary. Also adaptive-rank and random orders. A **shared1PL fixed panel**
  is evaluated under both estimators, separating estimation from panel choice.
- Missing delivery consumes an attempt without a score. Physical HTTP counts,
  known costs and unresolved-charge requests are exported, not inferred as zero.
- Retain diffuse-prior sensitivity and a second five-fold partition/draw seed38305.
  These are repeated analyses of the same responses, not new independent evidence.
- 2,000 paired source-record resamples operate on fixed cross-fitted losses. Their
  ranges do not include re-fitting, full prior/rank-map learning uncertainty, new
  responses or certified study-level independence/latent-truth coverage.

## Results

Primary bank-matched prior, seed38304, **fixed panels**, lower Brier is better:

| Respondent attempts |1PL|Model2PL|Train respondent-mean baseline|
|---:|---:|---:|---:|
|0|.138129|.138100|.137077|
|1|.137938|.138802|.137077|
|2|.134335|.133973|.137077|
|4|.128565|.128987|.137077|
|8 secondary|.127624|.128602|.137077|

Four-attempt **2PL minus1PL** Brier difference is **+.000422**, paired resample
range **[-.002392,+.003417]**. Under the **identical1PL panel**, the difference is
**+.000730**, range **[-.000915,+.002809]**. No established 2PL advantage.

Adaptive four-attempt Brier is .129914/.129183 (1PL/2PL); its 2PL-minus1PL range
`[-.002890,+.001247]` also crosses zero. In the second partition, fixed-panel
Brier is **.128934/.131535**, adaptive **.129109/.130115**. Method ordering depends
on policy/partition; neither refitting nor adaptive selection establishes a
reliable 2PL gain.

The fixed1PL four-attempt point improvement versus zero is about7%, but its
source-resample delta range **[-.025124,+.005507]** includes zero. This refit is
less decisive about gains than the earlier prospective experiment; the test set,
calibration partitions and instrument differ, so absolute Brier values across
those experiments are not a paired instrument comparison.

### Speed and practical limits

- Four fixed attempts yield **2.19/2.25 usable probe grades** and **28.75/27.42
  physical HTTP requests** on average (1PL/2PL). These are four respondents, not
  four literal API calls. The unchanged provider/tool missingness remains limiting.
- The entire cached0-through8 replay, including summaries, takes about **10ms**
  per item for fixed panels; adaptive about12ms. CLI timing checks: **1.6–2.2ms**
  for a posterior update (zero/null or four verified calibration grades)
  **after ~1.9s design reconstruction**, excluding Python import/startup overhead.
  These CPU checks supply no new model answers and are
  not end-to-end task-solving latency benchmarks.
- Fixed-panel four-attempt mean90% rank widths remain **66.4/64.4 percentile
  points**; median discrepancy versus the noisy disjoint reference-only posterior
  is12.9/13.5pp. These are not true difficulty errors or coverage guarantees.
- Random orders give four-attempt Brier .128495/.128634 with18.30 mean HTTP
  requests. This single random-order comparison does not establish an optimal
  cheap panel; fixed information selection has no demonstrated prediction-per-
  request advantage here. No new time/cost-aware policy was tuned on test outcomes.

**Practical default: retain the simpler1PL panel.** Both full-bank fixed designs
start with the same four model ordinals **10,6,8,15**: GPT-4.1 mini,
Qwen3.5-35B-A3B, DeepSeek v3.2, Nemotron3 Super. These are candidate deployment
prefixes, not a universal best panel or a promise of usable delivery.

The full131 2PL refit estimates ordinal10's discrimination at2.014 (marginal
local-Laplace90% interval1.064–3.813); other slope intervals include1. An apparent
parameter difference alone does not establish predictive/probe-efficiency gains.
Scientific/rights/training clearance and true difficulty are not certified.

## Usable offline estimator

`science_difficulty.py` loads the full131 fitted respondent draws and bank prior.
It performs **no model/API calls**. Supply only actual native binary grades;
`null` denotes an attempted but unavailable respondent and is not a wrong answer.
Reserved-reference/audit/unobserved respondents and duplicate JSON keys are
rejected. Outputs include difficulty, calibration-relative percentile, included14
mean-pass probability, model-conditional90% intervals, and the next panel member.

From this experiment directory:

```bash
# Inspect the no-item-evidence estimate and first recommended respondent.
OPENBLAS_NUM_THREADS=1 uv run science_difficulty.py --fit 1pl --labels '{}'

# Illustrative syntax ONLY: replace with actual verified outcomes for a NEW item.
OPENBLAS_NUM_THREADS=1 uv run science_difficulty.py --fit model_2pl \
  --labels '{"10":1,"6":null}'
```

Cache `load_design(...)` in a long-lived caller and call `estimate(...)` for fast
updates. Do not pass unverified self-assessments as grades or use calibration-item
predictions as held-out performance. Timings are saved on every CLI invocation
(default `../../scratch/exp383/irt-estimate-timings.csv`). The committed smoke CSV
contains zero-label/one-null and four-grade calibration-item timing checks, not
new or held-out science observations.

## Reproduction and artifacts

```bash
OPENBLAS_NUM_THREADS=1 uv run science_refit.py --output <fresh-primary-directory>
OPENBLAS_NUM_THREADS=1 uv run science_refit.py \
  --output <fresh-sensitivity-directory> --seed 38305
uv run science_refit_report.py --results <primary-directory> \
  --sensitivity <sensitivity-directory> --plots plots
```

Committed outputs: `data/science_refit131_v1/` and
`data/science_refit131_seed38305_v1/`: protocol/input/code hashes, train/test source
membership, fold model parameters, fixed panels, item-level curves, paired ranges,
metrics and descriptive full-bank model/item parameters. Full-bank reusable
calibrators: `deployment_anchors.json`; fixed prefixes: `deployment_panels.csv`.
Figure: `plots/science_refit131.png`; living presentation: `plots/summary.pdf`.
No new paid inference or active collector; earlier collection/analysis artifacts
and unrelated history remain unchanged. Validation:115 lightweight tests passed,
20 native-only skipped; Ruff/Pyrefly, input/code hashes, candidate-only traces,
identical reference denominators and privacy/history checks passed. Keep draft
PR384 for review; no merge or additional collection follows automatically.
