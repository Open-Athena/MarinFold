# Brier-gap diagnostics for the issue #375 reproduction

Code: `src/exp375/brier_diag.py` (`uv run python -m exp375.brier_diag`), tests `tests/test_brier_diag.py`.
Tables: `data/brier_diag/*.parquet`, full numbers with CIs in `data/brier_diag/REPORT.md`; figures in `plots/brier_diag/`.
Setting: the 30 reconstructed pilot proteins, MarinFold T=1 with N=512 rollouts, Brier against 600 MD frames (3 replicates x 200 frames),
scored on pairs with MD frequency f>0 ("md" universe), mean over proteins; 95% CIs are protein bootstraps (B=2000, seed 0).
AF2 is available for 25 of the 30 proteins.

**Scope.** The original protein list and forecaster definitions are not recoverable. Nothing here claims to have found them. The analysis asks which
assumptions *could* explain the gap, and how much each conclusion depends on them. Subset analyses are exploratory (30 proteins, ~23 named subsets):
read the CIs, not the point estimates.

## Targets from the first run

Source: the first-run comment on issue #375 (by gideonite, 2026-11-05). The figure is `docs/original_issue375_calibration.png`.

Brier table. The outcomes are MD frames. The data are ATLAS, 600 frames per protein, and 80 of about 1.9k ATLAS proteins.

| Proteins (split by MarinFold's own confidence) | n | MarinFold | AlphaFold2 | Experimental structure | Always guess the average |
|---|---|---|---|---|---|
| Most confident (samples agree) | 59 | 0.083 | 0.104 | 0.152 | 0.233 |
| Least confident (samples scatter) | 21 | 0.165 | 0.097 | 0.138 | 0.197 |
| All | 80 | 0.104 | 0.102 | 0.149 | 0.224 |

Calibration figure. The caption is "Contacts grouped by how often they appear in 1,000 predictions; 30 proteins."
The figure shows the temperatures 0.7, 1.0 (default) and 1.3. The x axis is the MarinFold frequency. The y axis is how often the contact is real.
The point x-positions at T=1 (bin means, read off the figure) are about 0.00, 0.01, 0.03, 0.07, 0.14, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85 and 0.96.
The bins are likely [0,.005), [.005,.02), [.02,.05), [.05,.1) and [.1,.2). Then the bins are 0.1 wide, and the last bin is [.9,1].
The T=1 curve follows the diagonal. The T=1.3 curve is above it (underconfident). The T=0.7 curve is slightly below it in the middle.

Unknowns. Reconstruct each item and document it. Never invent an item silently.
- The exact protein lists (30 and 80).
- The definition and threshold of the "own confidence" split.
- Which ATLAS replicates and frames the original used.
- The AF2 model source.
- The climatology aggregation (per protein or pooled).
- The Brier aggregation (per-protein mean or pooled).
- Whether the original scored all eligible pairs or only some.
- The bin edges.

Original vs reconstruction (md universe, all proteins):

| | MarinFold | AF2 | Exp | Climatology |
|---|---|---|---|---|
| original (80 proteins) | 0.104 | 0.102 | 0.149 | 0.224 |
| ours (30 proteins) | 0.174 [0.146, 0.203] | 0.147 [0.134, 0.159] (25 prot.) | 0.147 [0.136, 0.157] | 0.191 (per-protein f) / 0.201 (pooled f) |

## What is robust

1. **Exp matches, and is insensitive to most choices.** Exp is 0.12-0.17 in every protein subset (rigid 0.168, flexible 0.129). Its CI is narrow (+-0.01).
   The original 0.149 and its subgroup pattern (confident 0.152 / least 0.138; ours 0.153 / 0.132) are reproduced within CI.
2. **MarinFold is worse than Exp here, and this is not a sampling artefact.** MarinFold - Exp = +0.027 [0.003, 0.052] over 30 proteins.
   MarinFold beats Exp on only 47% of proteins. The original has MarinFold - Exp = -0.045.
   It is not rollout noise: N=128 -> 1000 changes Brier by <=0.001; additive shrinkage (alpha 0.5, 1) by <=0.0005; the O(1/n) bias correction by <0.0005.
   Bound on any sample-count fix: even N -> infinity gives 0.1739 vs 0.1741 at N=512 (an expected single-rollout forecaster would be 0.246).
3. **The "confident" group is where the gap lives.** Original MarinFold-confident is 0.083; ours (Jaccard split, 22 proteins) is 0.162 [0.136, 0.191],
   so the CI excludes 0.083. The "least confident" group is also worse than the original's 0.165 (0.206 [0.132, 0.275]), but that CI (8 proteins) is wide and does include 0.165.
   The direction of the split effect is reproduced (confident < least for MarinFold; confident > least for climatology and Exp), but the MarinFold contrast is about half the original size (0.044 vs 0.082).
4. **Climatology cannot be raised to 0.224 without also moving Exp.** Raising the f threshold, or adding experimental contacts, raises climatology and Exp together
   (f>=0.01: clim 0.219 per-protein / 0.234 pooled, but Exp 0.198, MarinFold 0.232). The original combination (clim 0.224 with Exp 0.149) is not on the path traced by any universe variant tried.
   Fewer MD frames (binomial thinning, an i.i.d. estimate) behaves the same way: 60 frames gives clim 0.219/0.233, Exp 0.195.
   Pair universes that add MarinFold-called pairs (f>0 or p>=0.05) lower every Brier (0.09-0.14), moving away from the targets.
5. **A single-structure AF2 forecaster cannot reach 0.102 in this universe under any plausible monotone transform.** Even the in-sample best recalibration
   (bin mean of f given the forecast; optimistic, so a lower bound) gives AF2 0.119-0.120 and Exp 0.122, which is more than 0.017 above the original AF2 value.
   This holds for hard contacts, pyconfind degree, and pLDDT-weighted variants.

## What is assumption-dependent

* **AF2 = Exp in our reconstruction; they differ by 0.047 in the original.** Hard AF2 contacts: 0.147; Exp 0.149; paired difference -0.003 [-0.008, 0.004].
  - pLDDT-scaled hard contacts (q = contact x min(pLDDT_i, pLDDT_j)/100): 0.140, i.e. -0.009 [-0.015, -0.002] vs Exp. Statistically detectable, but it is 0.04 short of AF2's advantage in the original. Zeroing contacts at low-pLDDT residues does less (0.145-0.146).
  - pyconfind degree as a soft probability (AF2 and Exp alike): 0.217. Much *worse*, because degrees of ~0.001-0.3 for pairs that are truly in contact in MD under-predict. Symmetric soft Exp gives the same 0.216.
  - None brings AF2 near 0.102 while keeping Exp near 0.149. The original AF2 forecast therefore probably carries information that a thresholded single model does not (see below).
* **Which proteins.** Subsets move MarinFold from 0.14 to 0.21 (CIs +-0.02 to +-0.07) while Exp stays in 0.12-0.17. The subsets closest to the targets are high-Jaccard half (n=15):
  MarinFold 0.145 [0.127, 0.166], Exp 0.157, clim 0.214; and easy x Jaccard-confident (n=13): MarinFold 0.143 [0.113, 0.172], Exp 0.152, clim 0.192.
  No subset reaches MarinFold 0.104; the lower end of the best CI is 0.113. Reaching a mean of 0.105 requires selecting the 15 proteins with the lowest MarinFold Brier, which is circular (their Exp is then 0.133 and clim 0.163).
  Short proteins help a little (length <=150: 0.146; the 10 short proteins that have N=1000 samples: 0.116), long proteins hurt (0.199). The original 80 proteins may differ in length distribution.
* **Forking-paths caution.** A random-subset null (same 23 subset sizes, 4000 draws) gives a family-wise p of 0.03 for "some named subset is as close to all three targets as the closest one".
  This is not evidence of cherry-picking luck alone: Jaccard is truly associated with per-protein MarinFold Brier (Spearman -0.44; with MarinFold - Exp -0.65), so Jaccard-based subsets are
  systematically closer. But it only brings MarinFold from 0.174 to ~0.145, still ~0.04 above 0.104. No subset is presented as the reproduction.
* **Split definition.** The entropy-based split gives the opposite pattern for MarinFold (confident 0.184, least 0.146), so the original "samples agree / scatter" split most likely resembled the Jaccard-type one. The split fraction sweep (2-16 proteins in the least-confident group)
  puts confident-group MarinFold at 0.142-0.166 and least-confident at 0.20-0.29; no choice gets near 0.083. See `task5_sweep.parquet`.
* **Climatology aggregation.** 0.191 (per-protein mean f) vs 0.201 (pooled f): a 0.01 effect; both below 0.224.

## What most plausibly explains the gap (hypotheses, not findings)

* **MarinFold side (+0.07 at the confident end).** The sample-count, calibration (monotone recalibration only helps to 0.154-0.158), universe and subset effects all fall short (each <=0.03, subsets <=0.03 at best).
  What is left: (a) a different protein population (the original used a mix with more easily folded, predictable, probably smaller proteins; we only tested what our 30 can show);
  (b) a different MarinFold forecast, e.g. different temperature/top-p/sampling or a conditioning/prompt format (we only used the T=1 default; not analysed here: T=0.7 and 1.3); (c) a differently constructed MD target (e.g. frames from the production trajectories of the original, other contact definition or cutoff).
  Item (c) would also move Exp and climatology, and Exp already matches.
* **AF2 side.** Most plausibly the original AF2 forecast was not a thresholded single AFDB model. Candidates: contacts from an AF2 distogram/probability output, an ensemble, or an AF2 model different from the AFDB v6 file we used. It is also possible that AF2 was evaluated on a different pair set from Exp.
* **Climatology.** The gap is explained by neither the universe nor frame thinning alone. A combination of a protein population with higher mean contact frequency (rigid/low-RMSF proteins give clim 0.22 and Exp 0.168 here) and a different frame set is plausible, but if the proteins were mostly rigid, Exp would also rise to ~0.17; Exp near 0.149 with clim 0.224 means the original had a relatively larger climatology-minus-Exp margin (0.075) than any subset or universe here (0.04-0.05; rigid subset 0.052).

## What data would settle it

1. The 80/30 protein lists, or at least IDs for a handful of proteins with their reported per-protein Brier numbers (one protein would pin down universe, frame, and forecaster definitions).
2. The AF2 forecaster definition and file (distogram probabilities, or the AF2 output that produced 0.102), and the MD frame set (replicates, stride, number of frames). Recomputing f for different strides needs pyconfind on the xtc (not done here, beyond binomial thinning estimates).
3. The raw MarinFold per-pair frequencies for any protein in the original run: comparing p_ij pair by pair would immediately separate "different forecast" from "different target".
4. A larger reconstruction (the full 80 or a stratified 80 from ATLAS) would tell if the 0.174 is stable under the original composition; with 30 proteins the MarinFold CI is [0.146, 0.203] and still excludes 0.104.

## Limits of this analysis

* The recalibration lower bound is in-sample and pooled; it overstates what a deployable calibrator could achieve.
* Frame-thinning is an i.i.d. approximation of a MD time series and can only shrink f>0; frame selections that add pairs (other strides, more frames) were not computed.
* Bootstrap CIs resample proteins only (MD and rollout noise are not resampled); 8-protein subsets have wide, possibly under-covering percentile intervals.
* Subsets were defined before looking at the Brier values but ~23 of them were compared; the family-wise p above addresses only random selection, not covariate-driven selection.
