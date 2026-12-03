# Science-item IRT recalculation (offline)

## Scope

Reuses **31 science items / 291 usable binary native grades / seven source-record
groups** from the completed v4 collection. There are 141 full passes. Missing
provider, interface, tool, format and limit outcomes remain missing, not zeros.
No new model, sandbox or billing calls; the collection is unchanged.

This is an explicitly **14-observed-respondent sensitivity**, not the unavailable
primary 16-model fit. Original model ordinals **2 and 5 have no usable grades**
and no estimated parameters. `roster.csv` preserves all 16 entries and the mapping;
all other tables use original ordinals, not silently shifted indices. Even the
14-observed-model panel has substantial, nonignorable missingness. Five observed
respondents have no full passes; apparent hardness includes agent/tool compliance,
not just scientific reasoning. The binary target is **full native-grader pass**,
not a threshold newly chosen on the observed partial rewards.

## Estimation and validation

Same anchored models as the MCQ analysis:

`P(pass_im) = sigmoid(a_m * (theta_m - b_i))`.

1PL fixes all `a_m=1`; model-discrimination 2PL estimates positive **respondent**
slopes (not conventional item slopes). Identification: sum(theta)=0 and
sum(log(a))=0. Fixed Gaussian prior SDs: theta 2, item difficulty 2.5, log-slope
0.35. No hyperparameter tuning on held-out outcomes.

- Full-bank MAP model/item parameters are saved for inspection and possible
  future anchoring, **never fed into the retrospective probe selector**.
- `full_fit_models.csv` contains thresholds/slopes and marginal **joint local
  Laplace 90% intervals**, using the full Hessian including item nuisance terms.
  `full_fit_items.csv` separates joint MAP/Laplace intervals from conditional
  new-item grid posteriors. These are not MCMC or calibrated true-rank intervals.
- **Exhaustive leave-one-source-group-out:** seven folds, 22–29 calibration items
  and 2–9 test items. Every item is tested exactly once. With seven unequal groups
  this is not always approximately 90/10; repeating splits would not create more
  independent sources. Each retained respondent has calibration grades in every
  fold. Fold parameters are exported as source-deletion sensitivity.
- Calibration-only respondent availability, empirical bank prior and rank map.
  Diffuse-prior sensitivity also retained. Random, greedy fixed-information and
  adaptive rank-variance query policies; **every budget 0–14**. Missing outcomes
  consume a query but add no label. Equal-query costs only: unknown fees are not
  guessed, and this rerun makes no dollar-saving claim.
- Plug-in and local-Laplace marginal anchor mixtures, initially eight draws and
  then **64 draws as a numerical sensitivity check**. The small mixture changes
  selector choices enough to affect intermediate-budget rank correlations; both
  versions are retained, not cherry-picked.
- **Paired prediction scoring** uses exactly the same observed labels for both
  models, excluding the union of their selected probes. Training-only smoothed
  respondent means provide a zero-item-query baseline on that same mask.
- 100 source-cluster bootstrap full-bank anchor fits (none unfit). Separately,
  2,000 source resamples of fixed cross-fitted prediction losses provide
  descriptive paired-difference ranges. Seven sources, no new responses: these
  are not calibrated frequentist coverage or whole-workflow bootstrap CIs.

## Results

### More variation, not clear evidence for respondent-specific discrimination

The full-bank item rankings agree at **Spearman 0.998**, Kendall tau-b 0.983
(four inversions among 465 pairs). Model-2PL MAP slopes range **0.847–1.199**;
**every marginal 90% slope interval includes 1**. This is weak information about
slopes under regularization, not proof that all true slopes equal one.

### Sparse probing gives useful coarse agreement

Below: adaptive rank policy, calibration-only bank-matched prior, **64-draw local
Laplace** check, pooled held-out items. Rank is against the *shared full-bank
model-2PL MAP reference*, which reuses observations and is optimistic—not latent
truth. No truth-based real rank coverage is claimed.

| Query attempts | 1PL rank rho | Model-2PL rank rho | Paired 1PL Brier | Paired model-2PL Brier | Same-mask respondent-mean Brier | Paired labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | −0.220 | −0.276 | 0.10200 | 0.10231 | 0.09988 | 291 |
| 2 | 0.665 | 0.661 | 0.08245 | 0.08106 | 0.08095 | 224 |
| 4 | 0.812 | 0.819 | 0.05533 | 0.05545 | 0.05911 | 182 |
| 8 | 0.921 | 0.936 | 0.03281 | 0.03268 | 0.03570 | 98 |
| 14 | 0.985 | 0.987 | — | — | — | 0 |

Zero-query correlations reflect source-specific learned population priors, not
item responses or useful intrinsic item ranking. Across budgets the unprobed
label set changes, so falling Brier curves are **not** a paired measure of
improvement with additional queries. Compare methods within a row. At budget 14,
no unprobed responses remain: high reference agreement is not predictive evidence.

At four queries, model2PL-minus-1PL Brier is **+0.000116**; descriptive source
resample range **[−0.000639, +0.001243]**. At eight queries it is **−0.000134**,
range **[−0.000746, +0.000553]**. Both straddle zero. Small mean benefits over
respondent-only predictions at some budgets are not robust 2PL superiority.

The initial eight-draw four-query rank result was **0.867/0.786** (1PL/model2PL),
versus **0.812/0.819** with 64 draws: low-draw selector variation can flip the
apparent ordering. Diffuse prior, random and fixed panels are also exported;
there is no policy-/prior-independent model2PL advantage established.

### Precise ranking is still not attained for most items

Same previous targets: **90% posterior probability within ±0.10 normalized bank
rank**, or **±0.05 mean pass probability over the included 14-model panel**.
The latter is not the original 16-model `q`; the unavailable models are not
silently assigned probabilities.

Under 64-draw bank-matched adaptive probing, **only 1/31 items** reaches the rank
confidence target for either model at any budget ≤14 (at seven attempts); **0/31**
reaches the pass-probability target. Other items are explicitly censored at 14,
not declared successful stops. Mean 90% rank-interval widths at 14 attempts are
**0.583 / 0.596** of the bank distribution—still very broad. Other exported
policies should not be searched post hoc for a universal minimal panel.

These are model-conditional posterior-confidence statements, not measured latent
coverage. Rank-map/population-learning uncertainty is not fully integrated; local
Gaussian mixtures do not solve bank shift or nonignorable missingness.

## Conclusion

**The new bank is more informative than the ceiling MCQs, and coarse ranking is
plausible with roughly 4–8 query attempts. It still does not establish precise
ranking from a tiny panel or a robust advantage for model-discrimination 2PL.**
Use 1PL as the simpler baseline; retain the 2PL sensitivity rather than assuming
it improves calibration. Only 31 items/seven sources, model-dependent censoring,
polarized all-fail/all-pass respondents and prior-regularized calibration limit
what can be learned. Source/reference/rights review remains separate; no transfer
claim to BioTasks GRPO, no scientific validation or new paid collection implied.

## Artifacts and reproduction

`data/science_irt_v1/` has the eight-draw study plus 100 source-bootstrap fits.
`data/science_irt_anchors64_v1/` has the 64-draw sensitivity, paired source ranges
and `report.json`. Both contain the original-ordinal roster, full item/model and
fold parameter tables, fixed query orders, every per-item budget trajectory,
confidence stops and aggregate curves. Protocols freeze inputs, implementation
hashes and settings. All artifacts are numeric/anonymous; no questions or keys.

```bash
# Use fresh output paths: the driver refuses to overwrite a completed analysis.
uv run science_irt.py --source data/science_tools_v4 --output data/science_irt_v1 \
  --anchor-draws 8 --bootstrap 100 --seed 38302
uv run science_irt.py --source data/science_tools_v4 --output data/science_irt_anchors64_v1 \
  --anchor-draws 64 --bootstrap 0 --seed 38302
uv run science_irt_report.py --results data/science_irt_anchors64_v1 \
  --eight-draws data/science_irt_v1 --plots plots
uv run build_summary.py
```
