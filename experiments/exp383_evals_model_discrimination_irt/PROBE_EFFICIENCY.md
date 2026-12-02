# Initial minimal-output / uncertainty experiment

This is the next analysis phase of **experiment #383**, not another paid matrix.
The existing bank and initial results have already been inspected. This is an
explicitly exploratory offline design, not a retrospective preregistration.
All analyses use the labeled post-hoc wrapper-parsed responses; the strict primary
remains unavailable for five respondents. No frozen BioTasks eval is an input.

## Estimands

The primary target is **difficulty percentile relative to the calibration bank**,
with larger percentiles meaning harder tasks. The calibration population is a
smoothed mixture of training-item difficulty posteriors, not a point-MAP histogram
that would conceal item uncertainty at the ceiling. We also report:

- latent difficulty `b`, on the identified IRT logit scale;
- `q(b)`, mean probability of key agreement across the 16 frozen respondents.

`q` is an interpretable probability-scale error target, but knowing a task is
probably easy is not equivalent to precisely ranking it among easy tasks.

## Frozen initial targets

For every new item and every prefix from **zero through 16 attempted outputs**:

- rank target: posterior probability of being within **0.10 normalized-rank
  units (ten percentile points)**
  of the posterior mean is at least **0.90**;
- probability target: probability of being within **0.05 in q** of its posterior
  mean is at least **0.90**.

These are separate stopping criteria. Select the first qualifying prefix without
looking at unqueried responses, full-panel estimates, or true errors. A rule that
never qualifies by 16 is censored/fails attainment, not called successful at 16.
Report attainment fractions and calls among attained items as well as average
calls including censored cases. The zero-output prior baseline is essential.
This identifies the smallest tested budget for these rules, not a proof of the
globally minimal subset across all possible panels.

## Training / test separation

Use five initial source-grouped approximately 90/10 splits, seed **38301**.
Fit respondent thresholds/slopes on the 90%; all population priors, fixed panels,
expected observation availability and prospective direct-response costs use
only that partition. The whole-bank fit is exported for inspection but is not
passed into query selection or stopping.

Compare 1PL with model-discrimination 2PL. Fix location by zero-sum thresholds
and scale by geometric-mean slope one. Keep the same Gaussian priors as the
first pilot. Freeze these model choices rather than tune them to the test items.

## Query policies

1. Random order (seeded, no replacement).
2. A **single fixed model ordering** learned from the calibration bank using
   greedy D-optimal information coverage across difficulty, with diminishing
   returns. Publish the actual ordered respondent ordinals. It is a heuristic,
   not exhaustive best-subset optimization.
3. Adaptive expected rank-variance reduction per attempted output.
4. The same adaptive reduction per prospective direct-response dollar.

The adaptive criterion exactly integrates both possible binary outcomes in the
discrete model via the law of total variance, rather than using the previous
Fisher proxy. Availability estimated from the calibration bank weights expected
information heuristically; this is not a claim that real missingness is ignorable.
A missing outcome still costs one probe and contributes no invented binary label.

## Uncertainty treatments

Compare a plug-in MAP instrument against an **eight-draw local Laplace marginal
mixture** over respondent parameters. The analytic Hessian includes nonlinear
log-slope terms; invert the full Hessian before extracting respondent covariance,
so item-difficulty nuisance coordinates are marginalized in that approximation.
No arbitrary curvature jitter is added: an indefinite Hessian is a failure to
report. Laplace is approximate and not MCMC. Source-bootstrap MAP instruments
remain an optional sensitivity, not a substitute for posterior parameter variance
at an all-correct response ceiling. Rank intervals condition on the estimated
calibration-bank rank map; they do not fully integrate uncertainty in that map
or in population-prior learning.

For each instrument ensemble compare:

- diffuse new-item prior, fixed N(0, 2.5²);
- calibration-bank-matched prior, averaging full training-item posterior densities
  per instrument draw (an empirical predictive approximation, not a hierarchical
  Bayesian fit).

Update the joint discrete instrument/difficulty mixture on each observed probe.
Conditional item intervals, parameter-mixture intervals, prior effects and
source-split variation must not be conflated.

## Error and calibration checks

**Real matrix:** compare sparse posterior means with full-panel posterior means
under the SAME frozen calibration instrument/prior. Report MAE for b/q/rank,
rank correlation, interval width, and full-reference posterior mass within sparse
intervals/tolerance regions. These are reference discrepancies/containment, **not
latent-truth coverage**. Full-panel estimates share responses with probes and
remain uncertain. Also report Brier/log loss on only unprobed observed responses.
All-success/tied/partial panels remain visible; no zero-output prior gets credit
for magically identifying a fine rank in an easy bank.

**Known-truth simulations:** generate 500 independent synthetic item experiments
per population and instrument family, with each experiment's instrument draw
and b fixed across its 16 simulated responses. These are CPU Bernoulli draws,
not provider calls. Test:

1. matched inference prior (model-conditional calibration baseline);
2. calibration-bank population (the actual easy/ceiling regime);
3. ability-spanning population with q between 0.1 and 0.9, without telling the
   inference prior about the shift (stress test).

Record true MAE/RMSE, 90% interval coverage and Monte Carlo binomial intervals,
plus actual tolerance-hit rates among confidence-stopped items. Simulations
characterize performance **conditional on their generating assumptions**, not
independent scientific validation or biology transfer. They expose potential
prior-driven overconfidence under population shift.

## Initial runs

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run probe_efficiency.py \
  --responses data/final_20261201/posthoc_explicit_choice \
  --output data/probe_efficiency_laplace_v1 --splits 5 --anchor-draws 8 \
  --simulations 500 --uncertainty laplace --seed 38301
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run probe_efficiency.py \
  --responses data/final_20261201/posthoc_explicit_choice \
  --output data/probe_efficiency_plugin_v1 --splits 5 --anchor-draws 1 \
  --simulations 500 --uncertainty plugin --seed 38301
```

Outputs: full-bank model/item parameter tables, per-prefix error/uncertainty
curves, confidence-stopping summaries, fixed-panel membership and hashed analysis
protocol. All fields are numeric counters/anonymous ordinals. No new paid calls,
question/reference publication, training approval or automatic additional cohort.

## Initial results

Both initial runs completed with **zero new paid calls**. Each exports 2,176
prefix-curve rows, 256 stopping summaries, fixed model sets, and full-bank
respondent/item parameter tables. Artifacts are in
`data/probe_efficiency_laplace_v1/` and `data/probe_efficiency_plugin_v1/`.

For the bank-matched prior with Laplace uncertainty and rank-adaptive selection,
mean stopping results across the five outer splits are:

| Fit | Rank-target attainment by 16 | q-target attainment by 16 | Mean attempted outputs for q, censored cases counted at 16 |
| --- | ---: | ---: | ---: |
| 1PL | 1.9% | 88.3% | 4.86 |
| Model-discrimination 2PL | 3.3% | 92.8% | 1.87 |

**No tested fixed prefix or adaptive budget up to 16 meets the rank-confidence
target for 90% of new items.** It is therefore not justified to recommend a
minimal 2/4-model set for *precise rank*. By contrast, the model-2PL bank-matched
prior crosses 90% q-confidence attainment at a fixed budget of one for the greedy
fixed panel and adaptive-rank policy. This is a descriptive posterior-confidence
crossing, not an empirically validated latent-error guarantee. The prior alone
already does much of the work in this extremely easy bank.

The first fold's information-only fixed prefixes begin at respondent ordinals:
1PL **0, 3, 1, 4**; model-2PL **0, 4, 1, 7**. These are illustrative calibrated
sets (the full per-fold ordering is saved), not globally optimal or portable
recommendations. Map ordinals through the frozen panel roster.

The known-truth checks expose the crucial limitation. Under the first fold's
bank-matched model-2PL generating mixture, the q rule stops immediately for all
500 simulated cases, with **91.2%** of truths within 0.05 (Monte Carlo 95% Wilson
interval **88.4–93.4%**). Under the *ability-spanning shifted population* the
same zero-query rule still stops, but only **3.4%** are within 0.05. Thus confidence
can be entirely prior-driven and fail badly under distribution shift. Rank in
this stress test is percentile relative to the original easy bank—not ability
to finely rank the shifted hard population, whose percentiles mostly saturate.

Matched-prior and bank-population simulations coincide when the inference prior
is bank-matched; shared random seeds make those rows the same cases, not
independent replications to pool. The two IRT families have different fitted
generating instruments, so their oracle simulation errors are not themselves a
head-to-head real-model-selection test.

Matched-mixture simulations check numerical/model-conditional calibration, not
whether the local Laplace approximation is a good posterior for biology. They
do not independently validate respondent calibration, multidimensionality,
guessing, non-ignorable missingness or real latent-truth coverage. At the rank
stopping point there are very few attained matched-bank cases, so binomial
uncertainty is wide; report the saved denominators/intervals, not just a hit rate.

![Laplace probe-efficiency curves](plots/probe_efficiency_laplace_v1.png)

## Decision

Recommend a small fixed set or adaptive rule only with its tolerance, attainment,
reference/simulation regime and uncertainty assumptions attached. If no rule
resolves rank sufficiently on this ceiling-limited bank, that is the result—not
a reason to quietly narrow intervals, break count ties, or retune on test outcomes.
