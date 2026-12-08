# Analysis methods (exp375)

All code is in `src/exp375/`; run `uv run python -m exp375.analyze --split pilot --temperature 1.0` (the runner writes `raw_samples/T{t:.2f}/`, so `--temperature` is necessary).

## Definitions
- Universe: all pairs i<j with j-i >= 6 (`config.MIN_SEP`) and both residues resolved (reference `resolved` mask), including pairs never sampled. Contacts in samples or reference that fall outside the universe are dropped and counted (`n_sampled_contacts_dropped`, `n_ref_dropped_outside_universe` in protein_metrics). Verify the upstream `>=6` vs `>6` convention separately.
- Per sample: contacts are canonicalised (i<j), self pairs dropped, duplicates collapsed *within a sample* before counting, so count_ij <= N.
- p_ij = count_ij / N, y_ij = 1 iff (i,j) is a reference contact. Nested subsets use the first n samples in ascending `sample_index` order (batches are merged and sorted; duplicate indices keep the first; gaps are flagged). Batches whose sidecar `sha256` is missing/mismatched are skipped and flagged.
- All proteins in one analysis use the same N (default min(1000, min available)); proteins with fewer samples are excluded and listed in `provenance.json`.

## Core data structure
Because p = k/N is discrete, a protein is summarised exactly by `hist[k, y]` (number of pairs with count k and label y). All metrics (Brier, reliability bins, decomposition, AUROC, AP, sharpness) are exact functions of this histogram, and bootstrap replicates are multiplicity-weighted sums of per-protein histograms.

## Aggregation
- `per_protein` (PRIMARY): each protein total weight 1 (pair weight 1/n_pairs). Brier is the mean of per-protein Brier scores; AUROC/AP are means of per-protein values (proteins lacking one class are skipped). Appropriate because the inferential unit is the protein and long proteins have ~L^2/2 pairs.
- `pooled`: each pair weight 1 (dominated by long proteins). AUROC/AP from the pooled histogram. Reported alongside.
- Both are reported everywhere (headline table, bins, bootstrap replicates).

## Brier, climatology, BSS
BS = mean (p-y)^2. Climatology reference: DEFAULT is *per-protein* (each protein's own base rate, BS_clim = weighted mean of ybar_p(1-ybar_p)); the pooled climatology ybar(1-ybar) is also reported (`bss_pooled`). BSS = 1 - BS/BS_clim. Per-protein climatology is the stricter reference since contact density varies with length/fold.

## Reliability bins
- `fixed10` (default plot): bin 0 is p = 0 exactly (it contains the vast majority of pairs and is shown separately, as a hollow square); bins 1..10 are right-closed (0,.1], ..., (.9,1.0]; p = 1 is in the last bin. A 1e-9 tolerance prevents float error (3/10*10 = 3.0000000000000004) from mis-binning edge values.
- `exact`: N+1 bins, one per attainable value k/N.
- Each bin stores n, sum p, sum y, sum p^2, sum p*y (plus sum p(1-p)); under `per_protein` weighting n is fractional (sum of 1/n_pairs weights). `n_raw` gives plain pair counts. Per-bin CIs come from the protein bootstrap (fixed10 only).
- Prediction distribution: fractions in p=0, 19 bins (0,.05],...,(.90,.95], (.95,1), p=1, overall and within y=0 / y=1.

## Murphy decomposition
With bins k, n_k pairs, mean forecast pbar_k, observed freq ybar_k, base rate ybar:
REL = sum n_k (pbar_k - ybar_k)^2 / n; RES = sum n_k (ybar_k - ybar)^2 / n; UNC = ybar(1-ybar).
- Binned (fixed10): BS = REL - RES + UNC + WITHIN, where WITHIN = sum_k [n_k Var_k(p) - 2 n_k Cov_k(p,y)] / n is the within-bin term (`resid_fixed10`). Exact to machine precision (tested to 1e-12).
- Exact bins (unique p = k/N): WITHIN = 0 so BS = REL - RES + UNC exactly (tested 1e-12). Requires all proteins to have exactly N samples.
- Under `per_protein` weighting the decomposition describes the weighted-pair mean, with UNC = ybar_w(1-ybar_w) using the weighted pooled base rate (not the mean of per-protein UNC); BSS uses per-protein climatology, so 1-BS/UNC differs from `bss`.
- ECE (sum n_k |pbar_k - ybar_k| / n) is also reported (fixed10).

## Discrimination
AUROC (ties = 1/2) and average precision (sklearn step definition) are computed exactly from the histogram; checked against rank-based and brute-force implementations. High calibration with low AUROC/AP or high p=0 mass flags a "calibrated but uninformative" forecast.

## Bootstrap
Protein-level cluster bootstrap: B=2000 (default) multinomial resamples of the P proteins, fixed seed (default 0), identical resamples shared across metrics and across conditions in `paired_bootstrap` (diff = A - B on the intersection of protein ids; sign-based two-sided p). Percentile 95% CIs (headline, bins, convergence); BCa (jackknife over proteins) reported in the headline table when P >= 3. Proteins are treated as exchangeable draws; no stratification by familiarity (subgroups are bootstrapped separately).

## Convergence / Monte Carlo
- Nested subsets n in {16,...,512,1000} up to N. For each n: per-pair deviation of p_n from p_N (RMSE, max abs; biased low as n -> N because the subsets are nested, so use for stability, not error), and Brier/BSS/REL/RES/AUROC/AP with protein-bootstrap CIs.
- Finite-sample bias: E[Brier_n] = Brier_inf + E[p(1-p)]/n. The unbiased estimate is Brier_n - mean[p_hat(1-p_hat)/(n-1)] (`brier_unbiased`, `bss_unbiased`), unbiased for the Brier of the true per-pair sampling probability if samples are iid (verified by simulation). REL/RES are not corrected.
- Variance split: `provenance.json:variance_components` compares the SE of mean Brier under the protein bootstrap with the SE under a within-protein rollout bootstrap (resample the N samples; proteins fixed). The protein SE is the one that matters for generalisation claims; the rollout SE is pure Monte-Carlo error and shrinks as 1/sqrt(N).

## Exact vs approximate
Exact: pair counts, histograms, Brier, BS decomposition identities, AUROC/AP, binning. Approximate/statistical: bootstrap CIs (percentile may under-cover with few proteins; BCa shown), the unbiased Brier correction (assumes iid rollouts), deviation-vs-max-N (nested). Not modelled: dependence between proteins in the same fold family, and sample-level dependence if RNG streams overlap.

## Issue #375 reproduction (src/exp375/repro375.py)
`uv run python -m exp375.repro375 --split pilot30|table80` (temperature-namespaced raw samples `raw_samples/T{t:.2f}/`; `exp375.analyze --temperature 0.7 1.0 1.3` analyses several conditions into `data/T{t:.2f}/`).
- Brier vs MD frames uses the exact identity mean_t (q - y_t)^2 = (q - f)^2 + f(1 - f); climatology for a constant c is n c^2 - 2 c sum f + sum f; per-protein climatology c=mean f gives c(1-c).
- Climatology variants: per-protein mean f and pooled mean f; aggregation: per-protein mean and pooled; both reported.
- Candidate scored-pair universes (all, f_or_p, f_or_ref, md, forecast_union, union) are compared via `universe_diagnostic.parquet`; the universe whose climatology is nearest 0.224 is the reconstruction candidate. All-pairs base rate is tiny so a narrow universe is expected.
- Confidence split (reconstructed): mean pairwise Jaccard of rollouts (first 200) or negative mean entropy of p; the 21/80 lowest-scoring proteins are "least confident"; threshold is stored in `repro375.json`; `--conf-threshold` applies a fixed value.
- Calibration: bins [0,.005),[.005,.02),[.02,.05),[.05,.1),[.1,.2),[.2,.3)..[.8,.9),[.9,1.0]; x = mean p, y = mean MD freq (or experimental label); pooled and per-protein-weighted; p=0 included and excluded variants; protein-bootstrap CIs.

## Two-level bootstrap calibration CIs (src/exp375/calib_ci.py)
`uv run python -m exp375.calib_ci --split pilot30 --temperatures 0.7 1.0 1.3 --n 256 [--B 1000] [--extra 1.0:512]` -> `data/calibration_ci/{calib_ci_bins,calib_ci_smooth}.parquet`, `REPORT.md`, `plots/calibration_ci/`.
- Replicate: draw P proteins with replacement (same multiplicities as the protein-only bootstrap, seed 0); for each drawn copy draw its N rollouts with replacement (multinomial w, sum N), count_ij = w @ incidence, p_ij = count/N; re-bin (original-style bins) and recompute per-bin mean p (x) and observed frequency y (experimental label and MD frequency). Rollout resampling moves pairs between bins, so x is random too (errors-in-x); per-bin x/y percentile CIs, sd, corr(x,y), the replicate-wise deviation y-x (CI excluding 0 = off the diagonal) and the weighted pair count CI are reported.
- Sources compared on the same bins/B: `protein` (proteins only, identical to repro375 curves), `rollout` (proteins fixed, one rollout resample per protein per replicate), `two_level`.
- Efficiency: per protein a sparse rollout x ever-sampled-pair incidence (scipy.sparse); never-sampled pairs stay p=0 and enter as constants in H[0]. Everything is a function of H[k] = (n_pairs, sum f, sum exp) for count k=0..N, so bin stats are one matrix product. Weightings: pooled (pair weight 1, as original) and per_protein (1/U_p). B=1000 for 3 temperatures at n=256 plus T=1 at n=512 takes ~20 s on a laptop CPU (single process).
- Supplementary smooth check (`calib_ci_smooth.parquet`, `smooth_isotonic_*`): weighted isotonic regression (own PAVA) of y on p over the same H[k] histogram, re-fit in every replicate of each source; no bin edges. Labelled supplementary in figures; isotonic curves are monotone by construction and slightly step-like.
- Caveats: percentile intervals; rollouts within a protein are treated as iid; the bootstrap-mean of y in sparse bins can differ from the plug-in (see `*_bootmean`); proteins from one fold family are not modelled.
