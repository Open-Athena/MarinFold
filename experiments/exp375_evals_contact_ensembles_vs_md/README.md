---
marinfold_experiment:
  issue: 375
  title: 'exp: is MarinFold''s conformational ensemble aleatoric or epistemic? (contact ensembles vs MD)'
  kind: evals
  branch: main
---

# exp: is MarinFold's conformational ensemble aleatoric or epistemic? (contact ensembles vs MD)

**Issue:** [#375](https://github.com/Open-Athena/MarinFold/issues/375) · **Kind:** `evals` · **Branch:** `main`

## Question

When MarinFold's sampled rollouts disagree about a protein's contacts, is the spread **aleatoric** (the protein really samples several conformations) or **epistemic** (the model does not know the one structure)? Does the model's contact ensemble match molecular dynamics, is it calibrated, and does it show any thermodynamic structure?

## Hypothesis

Mostly epistemic. Training documents carry one static structure each (AFDB, ESM-Atlas, PDB, MPNN redesigns), so nothing in training shows conformational spread. Prior evidence: each rollout is one coherent structural hypothesis that is not more likely to be right (#211); rollouts overlap at Jaccard ~0.28 (#326/#328); 100 rollouts found both folds on 1 of 15 fold-switch pairs (#326).

## Approach

- Model: `contacts-v1-exp277-m2-p06-full-epoch-1.5B` (default).
- Ground truth: MD contact frequencies only (ATLAS first; mdCATH for the temperature axis). No BioEmu or other generative baselines in this round.
- Contacts on every MD frame and on the PDB structure use the contacts-v1 definition (pyconfind, degree >= 0.001, |i-j| >= 6), so `f_ij` is directly comparable to the model's per-pair rollout frequency `p_ij`.
- 1000 rollouts per protein at T=1, top-p=1, top-k=0 (unbiased samples), plus a temperature sweep on a subset.
- Phase 1: diversity and modes. Phase 2: `p_ij` vs `f_ij`, focused on pairs that vary in MD. Phase 3: calibration vs static structure and vs MD; the aleatoric/epistemic test asks whether model spread follows MD flexibility after controlling for difficulty (static-structure precision, MSA-free proxies). Phase 4: physical-constraint and Boltzmann probes, gated on Phase 3.
- Pilot first: ~30 ATLAS proteins stratified rigid/flexible x easy/hard.
- Compute: sa-control SLURM production partition, budget ~15 GPU-hours.

### What this run did

This run is the pilot of the plan above, on one laptop. It differs from the plan in these points:

- **Compute:** one MacBook Air (Apple M5, 24 GB, MPS, bfloat16), not SLURM. Generation took about 23 hours in total (`data/timings.csv`).
- **Proteins:** 30 ATLAS proteins (`pilot30`), 41 to 380 residues, stratified rigid/flexible x easy/hard. The set is rebuilt from seed 375, because the protein list of the first run (issue comment of 2026-11-05) was not available. See `docs/DATASET.md`.
- **Rollouts:** 512 per protein at T=1 (1000 for 10 short proteins), and 256 per protein at T=0.7 and T=1.3. Unless stated, results use the first 256 rollouts. `docs/CHECKS.md` shows that 256 rollouts give the same calibration and Brier scores as 1000.
- **Sampling:** T=1, top-p=1, top-k=0, set explicitly in `model.generate()`. The upstream transformers backend does not turn top-k off for `top_k=0` (see "Sampling checks").
- **MD ground truth:** ATLAS only. 600 frames per protein: 3 replicate runs x 200 frames, 0.5 ns apart. mdCATH is not used.
- **Phases:** phases 1 to 3 are done. Phase 4 (physical-constraint and Boltzmann probes) is not run.
- **Added:** a recording of every token probability in 256 rollouts per protein, to examine one rollout step by step.

## Success criteria

- A per-protein and per-pair table of model vs MD contact frequencies on the pilot set, with calibration curves.
- A clear answer to: after controlling for difficulty, does model spread track MD flexibility (partial correlation with CI)?
- Decision on whether to scale to ~300 proteins and run Phase 4, or go straight to MD-document fine-tuning.


## Results

All numbers are for the 30 pilot proteins at T=1 with 256 rollouts per protein, unless stated. Intervals are 95% bootstrap intervals over proteins, unless stated. A "contact" uses the contacts-v1 definition throughout.

### Summary

1. **The rollout spread is mostly epistemic.** Two MD frames of one protein share a median 59% of their contacts. Two rollouts share a median 10%. No protein has rollouts that agree more than its MD frames.
2. **The spread does not follow flexibility.** MarinFold is no more uncertain about contacts that vary in MD than about contacts that are stable in MD (difference -0.004, CI -0.022 to 0.016).
3. **Across rollouts, calibration is good.** Contact frequencies are well calibrated at T=0.7, mildly underconfident at T=1 and clearly underconfident at T=1.3.
4. **Within one rollout, the model trusts its own earlier contacts too much.** It is calibrated when the earlier contacts are mostly correct and strongly overconfident when they are mostly wrong.
5. **Confident rollouts are more accurate.** Within a protein, the top quarter of rollouts by log-probability has 31% of contacts correct over the first 10% (33% over the whole rollout), against 25% (24%) for the bottom quarter. The most confident rollout is at the 76th percentile and does not find the best one. Agreement with the other rollouts ranks better (Spearman 0.67 against 0.48).
6. **The Brier table of the first run is not reproduced.** MarinFold scores 0.174 here against 0.104 there, and the experimental-structure baseline matches (0.147 against 0.149).

### 1. Calibration across rollouts

For each residue pair, p is the share of rollouts that contain the pair. The figure compares p with the share of those pairs that are contacts in the experimental structure.

![Calibration at three temperatures](plots/calibration_ci/calibration_two_level_exp_pooled.png)

- **T=0.7:** near the diagonal. Above p = 0.9 it is slightly overconfident.
- **T=1:** mildly underconfident between p = 0.6 and 0.9, by 5 to 10 points. The interval excludes the diagonal there.
- **T=1.3:** clearly underconfident from p = 0.3 upward, by up to 25 points.

The error bars come from a two-level bootstrap: proteins, then rollouts within each protein. The protein level dominates the width (`plots/calibration_ci/ci_sources_exp_pooled.png`).

Against MD contact frequency, T=1.3 gives the same result. At T=0.7 and T=1, the bins from p = 0.8 upward are slightly overconfident, because MD frames lose some contacts of the start structure (`plots/calibration_ci/calibration_two_level_md_pooled.png`).

This agrees with the calibration figure of the first run (`docs/original_issue375_calibration.png`). Full tables: `data/calibration_ci/REPORT.md`.

### 2. Brier scores against MD frames

Each MD frame is one outcome for each residue pair. The scores below cover the pairs that are in contact in at least one MD frame, as a mean over proteins. Lower is better.

| Forecaster | First run (80 proteins) | This run (30 proteins) |
|---|---|---|
| MarinFold (T=1) | 0.104 | 0.174 [0.146, 0.203] |
| AlphaFold2 | 0.102 | 0.147 [0.134, 0.159] (25 proteins) |
| Experimental structure | 0.149 | 0.147 [0.136, 0.157] |
| Climatology | 0.224 | 0.191 (per-protein rate), 0.201 (pooled rate) |

- The experimental-structure baseline matches, so the MD targets and the contact definition are probably the same as in the first run.
- MarinFold is worse than the experimental structure here: the difference is +0.027 [0.003, 0.052], and MarinFold wins on 47% of proteins.
- The number of rollouts is not the cause. From 128 to 1000 rollouts the Brier score changes by 0.001 or less.
- The protein set is the most likely cause. Subsets move MarinFold between 0.14 and 0.21 while the experimental structure stays between 0.12 and 0.17. No subset reaches 0.104.
- AlphaFold2 here is the AFDB model with hard contacts. It scores the same as the experimental structure, so the AlphaFold2 forecaster of the first run was probably built differently.

The protein list of the first run would settle this. `docs/BRIER_DIAG.md` lists what was tested and what data would decide it.

### 3. How much MD contact maps vary

MD contact maps vary moderately and change slowly.

![MD overlap against time lag](plots/mdvar/lag_and_exp.png)

| Quantity (Jaccard overlap of two contact maps) | Median over proteins [quartiles] |
|---|---|
| Two MD frames of one protein | 0.59 [0.54, 0.64] |
| Frames 0.5 ns apart | 0.69 [0.64, 0.71] |
| Frames 99.5 ns apart | 0.55 [0.51, 0.61] |
| Frames of the same replicate run | 0.62 [0.58, 0.65] |
| Frames of different replicate runs | 0.57 [0.52, 0.63] |
| Experimental structure and an MD frame | 0.59 [0.54, 0.65] |

- **Contacts persist.** Near frames are more alike than distant frames, and each replicate run settles into slightly different contacts.
- **The contact definition is permissive.** Of the pairs in contact in at least one frame, 14% are stable (in 90% of frames or more), 35% are variable and 51% are rare (under 10% of frames).
- **The experimental structure is a typical frame.** It overlaps an MD frame as much as another MD frame does.
- **Flexible proteins vary more.** Frame overlap falls with the ATLAS average RMSF (Spearman -0.52, CI -0.78 to -0.12).
- **Three small flexible proteins are exceptions** (6asd_C, 6fbz_B, 1jyo_F). Their frames overlap by 0.11 to 0.17.

Mean frame overlap equals the overlap of independent draws at the same per-pair frequencies (0.588 against 0.589). That comparison cannot separate threshold noise from motion, because mean overlap depends almost only on the frequencies. `docs/MDVAR.md` has the methods and a correction on this point.

### 4. Rollouts against MD

![Rollout overlap against MD overlap](plots/mdvar/rollout_vs_md_jaccard.png)

| Quantity | Median over proteins [quartiles] |
|---|---|
| Overlap of two rollouts | 0.095 [0.035, 0.31] |
| Overlap of two MD frames | 0.59 [0.54, 0.64] |
| Overlap of a rollout and an MD frame | 0.12 [0.03, 0.32] |
| Overlap of a rollout and the experimental structure | 0.12 [0.04, 0.35] |
| Precision of a rollout against the experimental structure | 0.19 [0.07, 0.50] |
| Contacts per rollout / contacts per MD frame | 1.19 |

- **Rollouts are about four times less consistent than MD frames.** The median ratio of rollout overlap to MD overlap is 0.24. No protein is above the diagonal in the left panel.
- **There are two groups of proteins.** In 12 of 30, rollouts mostly agree (overlap 0.26 to 0.53). In 16 of 30, they barely agree (overlap below 0.1).
- **Rollouts are not MD-like alternatives.** A rollout overlaps an MD frame as much as it overlaps the experimental structure.

### 5. Does rollout spread follow MD flexibility?

No. This is the aleatoric or epistemic test of the issue.

| Test | Result |
|---|---|
| Rollout uncertainty p(1-p) on MD-variable pairs minus MD-stable pairs | -0.004 (CI -0.022 to 0.016) |
| Rollout overlap against MD overlap, Spearman | +0.25 (CI -0.08 to 0.53) |
| The same, with rollout precision held fixed (partial Spearman) | -0.48 (CI -0.73 to -0.05) |
| Rollout overlap against ATLAS average RMSF, Spearman | -0.21 (CI -0.54 to 0.17) |
| The same, with rollout precision held fixed | +0.37 (CI -0.08 to 0.65) |
| Rollout frequency p against MD frequency f on MD-variable pairs, Spearman | 0.26 (CI 0.18 to 0.36) |

- A weak positive relation appears only with no control for difficulty. With rollout precision held fixed, it goes away or changes sign.
- Rollout overlap and rollout precision are coupled, so the partial correlations are unstable. Read them as "no evidence for a positive relation".
- Rollout overlap follows accuracy: proteins that the model gets right have consistent rollouts (Spearman 0.95 between rollout overlap and rollout precision).
- Within the MD-variable pairs, p carries some information about f (0.26). That is a property of pairs, not a relation between proteins and flexibility.

![Rollout frequency against MD frequency](plots/mdvar/p_vs_f_variable_pairs.png)

Full tables: `data/mdvar/REPORT.md`.

### 6. Inside one rollout

Every token probability was recorded for 256 rollouts of each protein: 7,680 rollouts, of which 98% reach the end token.

![Precision by position in the rollout](plots/steps/precision_vs_position.png)

- **Early contacts are not more reliable.** Precision against the experimental structure is 0.27 in the first tenth of a rollout, about 0.29 in the middle and 0.27 in the last tenth.
- **Rollouts share almost nothing early.** Two rollouts of one protein overlap by 0.003 on their first contact and 0.04 on their first 30. The order of contacts looks random, as in the training documents.
- **The second position narrows, the first does not.** Each contact is two position tokens. The entropy of the first falls from 4.6 to 4.2 nats through the rollout. The entropy of the second falls from 2.5 to 1.2 nats.
- **The model grows more confident.** The mean token log-probability is -2.50 nats over the first 5% of a rollout and -2.07 nats over the full rollout.
- **Confident rollouts are more accurate.** Rank the rollouts of a protein by mean token log-probability, over the first 10% or over the whole rollout. The table gives means over the 30 proteins (`data/steps/confidence_selection.csv`). Precision is against the experimental structure.

| Confidence measured over | Spearman with precision | Top quarter | Bottom quarter | Most confident rollout | Best rollout |
|---|---|---|---|---|---|
| First 10% | 0.34 | 0.31 | 0.25 | 0.35 | 0.46 |
| Whole rollout | 0.48 | 0.33 | 0.24 | 0.36 | 0.46 |

- **The whole rollout is a better signal than the first 10%.** The Spearman correlation rises from 0.34 to 0.48. The top quarter beats the bottom quarter in 29 of 30 proteins at both points. The mean precision of all rollouts is 0.29.
- **The most confident rollout does not find the best rollout.** It sits at about the 76th percentile of the precision of its protein (0.74 for the first 10%). It beats the protein mean in 24 of 30 proteins. Its precision is 0.36 and the best rollout reaches 0.46.
- **Part of the effect is selectivity.** The top quarter writes fewer contacts (152 against 173 for the bottom quarter over the whole rollout, 155 against 170 for the first 10%). F1 shows the same direction: the within-protein Spearman of the log-probability with F1 is 0.43 over the whole rollout (`data/steps/REPORT.md`).
- **Agreement with the other rollouts ranks better than the model's own log-probability.** The within-protein Spearman of `agree_final` with precision is 0.67 over the whole rollout, against 0.48 for the log-probability.

![Token entropy and log-probability by position](plots/steps/token_curves.png)

Full tables: `data/steps/REPORT.md`.

### 7. Calibration of one rollout step

Training documents list contacts in random order. The next contact is then a uniform draw from the contacts that remain. So the probability that the model writes pair (i, j) next, times the number of contacts still to come, is the implied probability that (i, j) is a real contact, given the contacts already written. The probability is doubled for the two residue orders. A check with the model on 90 contacts gives a mean factor of 1.94 (`data/stepcalib/order_check.json`).

![Per-step calibration by accuracy of earlier contacts](plots/stepcalib/reliability_by_prefix_precision.png)

| Share of earlier contacts that are correct | Share of written contacts | Observed, where implied is 0.99 |
|---|---|---|
| 0 to 25% | 53% | 0.25 [0.16, 0.33] |
| 25 to 50% | 20% | 0.72 [0.63, 0.79] |
| 50 to 75% | 25% | 0.88 [0.85, 0.91] |
| 75 to 100% | 2% | 0.93 [0.90, 0.95] |

- **Right track: calibrated.** When half or more of the earlier contacts are correct, an implied 0.99 is right 88 to 93% of the time. Lower probabilities are slightly underconfident.
- **Wrong track: strongly overconfident.** When fewer than a quarter are correct, an implied 0.99 is right 25% of the time. That case covers 53% of written contacts.
- **Likely cause.** In training, the earlier contacts of a document are always true. In a rollout, they are the samples of the model, and the model treats them as true.
- Over 256 rollouts these errors mostly cancel. That is why the frequencies of section 1 are calibrated while one rollout is not.

Intervals in this section are two-level bootstrap intervals. The analysis covers 1.25 million written contacts; 15% of implied probabilities exceed 1 and are clipped to 1. The groups are correlated with protein difficulty. An ad hoc check within proteins, which is not in the committed code, found the same direction in 16 of 17 proteins with enough data. Full tables: `data/stepcalib/REPORT.md`.

### 8. Sampling checks

- **`top_k=0` does not turn top-k off in the upstream transformers backend.** `TransformersBackend.sample_completions` passes `top_k` to `generate()` only when it is above 0. The checkpoint has no `generation_config.json`, so the transformers default of 50 applies. This run calls `model.generate()` directly with `top_k=0` and asserts that no truncating logits processor is active (`src/exp375/inference.py`, `docs/BENCHMARK.md`).
- **Upstream defaults are top-p=0.95 and top-k=50.** The settings of the issue must be passed explicitly.
- **256 rollouts are enough.** Per-pair frequencies deviate from the 1000-rollout values as binomial noise predicts, and Brier scores move by 0.001 or less (`docs/CHECKS.md`).
- **float32 gives the same result as bfloat16.** On 3 proteins, no statistic is outside the spread between two bfloat16 sample sets.

### Status of the success criteria

- **Tables of model and MD contact frequencies, with calibration curves:** done per protein (`data/mdvar/per_protein.parquet`) and for the MD-variable pairs (`data/mdvar/pairs_variable.parquet`). Calibration curves are in `data/calibration_ci/`. The per-pair tables for all pairs are not committed; `python -m exp375.analyze --split pilot30 --temperature 1.0` rebuilds them from the rollouts.
- **Does model spread follow MD flexibility with difficulty held fixed:** answered in section 5. No.
- **Decision to scale to about 300 proteins and run Phase 4, or to go to MD-document fine-tuning (#376):** open. This pilot does not decide it.

## Conclusion

On 30 ATLAS proteins, the spread between MarinFold rollouts is mostly epistemic. Rollouts differ from each other far more than MD frames do, and the spread does not follow the contacts or the proteins that move in MD. Rollout consistency follows accuracy.

The contact frequencies over many rollouts are well calibrated against the experimental structure at T=0.7 and T=1. One rollout is not: the model conditions on its own earlier contacts as if they were true, and it is strongly overconfident when they are wrong.

The model has some knowledge of which rollouts are good. The log-probability of a rollout ranks the rollouts of a protein by final accuracy: Spearman 0.34 over the first 10% and 0.48 over the whole rollout. The most confident rollout sits at the 76th percentile and does not find the best rollout. Agreement with the other rollouts ranks better (0.67).

## Limits

- **Protein set.** The 30 proteins are a seeded reconstruction, not the proteins of the first run. The Brier comparison depends on this.
- **One temperature for most analyses.** The MD comparison and the step-wise analyses use T=1. Only calibration covers T=0.7 and T=1.3.
- **Permissive contact definition.** Half of the pairs in contact in at least one MD frame are in under 10% of frames. Only binary contact maps are stored, so a stricter threshold needs a new pass over the trajectories.
- **Short simulations.** Each replicate run is 100 ns. Slower motion is not in the ground truth.
- **Rollout artifacts are local.** The rollouts (46 MB) and the per-protein contact maps (8 MB) are not in git and not in the HF bucket. Publication needs a token with write access to `open-athena`.

## Reproduce

Run all commands from this directory. The analysis steps are CPU only and take under 2 minutes in total.

```bash
uv sync
source checkpoints/ENV.sh                       # keeps the checkpoint cache in checkpoints/hf_cache

# Inputs (hours; needs network and, for the rollouts, a GPU or Apple Silicon)
uv run python -m exp375.dataset build           # ATLAS index -> data/proteins.parquet
uv run python -m exp375.dataset fetch --split pilot30
uv run python -m exp375.dataset reference --split pilot30
uv run python -m exp375.dataset md --split pilot30
uv run python -m exp375.dataset md-frames --split pilot30
uv run python -m exp375.dataset af2 --split pilot30
scripts/phaseA.sh                               # T=1 rollouts, and the float32 check
scripts/phaseC.sh                               # T=0.7 and T=1.3 rollouts
scripts/phaseB_steps.sh                         # T=1 rollouts with per-token recording

# Analysis (reads raw_samples*/ and data/reference*/, writes data/ and plots/)
uv run python -m exp375.repro375 --split pilot30 --temperatures 0.7 1.0 1.3 --n 256
uv run python -m exp375.calib_ci --split pilot30 --temperatures 0.7 1.0 1.3 --n 256 --extra 1.0:512
uv run python -m exp375.brier_diag
uv run python -m exp375.checks samplecount
uv run python -m exp375.checks fp32
uv run python -m exp375.mdvar --split pilot30
uv run python -m exp375.steps --split pilot30
uv run python -m exp375.stepcalib --split pilot30 --B 1000
uv run python scripts/prefix_confidence.py
uv run python scripts/collect_timings.py

# Slides
uv run python scripts/write_plot_meta.py
uv run python build_summary.py                  # writes plots/summary.pdf

uv run pytest                                   # 78 tests, no model needed; 1 test is skipped when the ATLAS data is absent
```

The analysis commands above reproduce the committed tables and figures byte for byte from the local rollouts, except for the run-time fields in `data/calibration_ci/`.

## Files

| Path | Content |
|---|---|
| `src/exp375/` | Rollout engine and runner, ATLAS dataset builder, analysis modules |
| `scripts/` | Launch scripts for the rollout phases, the inference benchmarks of `docs/BENCHMARK.md`, small analyses |
| `tests/` | Unit tests for the runner and every analysis module |
| `docs/` | Methods and working notes: `CONTRACT` (data schema), `DATASET`, `BENCHMARK`, `ANALYSIS`, `CHECKS`, `BRIER_DIAG`, `MDVAR` |
| `data/proteins.parquet` | The protein sets, with sequences and strata. `in_pilot30` marks the 30 proteins used here |
| `data/<analysis>/` | Summary tables (parquet, JSON, CSV) and a `REPORT.md` for each analysis |
| `data/timings.csv` | Generation time per protein and sampling condition |
| `plots/<analysis>/` | Figures, each with a `.meta.json` sidecar |
| `plots/summary.pdf` | Slides: narrative, then every figure with its generating command |
| `configs/` | Sampling config, the effective config of each rollout run, the MarinFold commit of the runs |
| `checkpoints/SHA256SUMS.txt` | Checksums of the checkpoint files |

## Runs

- **Model:** `contacts-v1-exp277-m2-p06-full-epoch-1.5B`, `hf://buckets/open-athena/MarinFold/checkpoints/contacts-v1-exp277-m2-p06-full-epoch-1.5B/hf/step-266344`. Checksums are in `checkpoints/SHA256SUMS.txt`.
- **Code for the rollouts:** `marinfold` at commit `45de96d2817cf147758f0606edd293e45ed36e60` (`configs/UPSTREAM_COMMIT`).
- **Rollout runs:** no W&B runs. The effective config of each run is in `configs/runs/`, and each batch of rollouts has a sidecar with the config hash, the seed and the timings. Base seed 375.
- **Machine and software versions:** `docs/BENCHMARK.md`.
