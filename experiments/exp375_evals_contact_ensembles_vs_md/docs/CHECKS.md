# Sanity checks: sample count and fp32 vs bf16

Code: `src/exp375/checks.py` (`uv run python -m exp375.checks samplecount|fp32`). Outputs: `data/checks/*.parquet|json`,
`plots/checks/*.png|pdf`. Tests: `tests/test_checks.py`. Setting: T=1, top_p=1, top_k=0; calibration bins = original-style `DEFAULT_EDGES`;
Brier aggregation = per-protein mean; bootstrap = protein-level, B=2000 (calibration B=1000), seed 0.

Caveat that applies to every nested comparison: the first n samples are a subset of the first 1000 (or 512), so "n vs 1000" differences are
biased LOW for n near the reference (shared samples). For per-pair p this is exact and we compare to `sqrt(p(1-p)(1/n - 1/N))`; for metrics the
bias-corrected Brier (E[p(1-p)]/(n-1) removed) is the cleaner check on whether the plug-in drift is pure finite-n bias.

## Recommendation

- **n=512 is effectively indistinguishable from 1000** for every quantity checked. **n=256 is sufficient for the headline Brier/calibration
  numbers** (shifts are 1-2 orders of magnitude below the protein-sampling uncertainty), with two small caveats: (i) plug-in Brier/BSS has a
  deterministic O(1/n) bias, tiny at 256 (see below) and removable with the bias-corrected estimator; (ii) per-pair p_ij for p >= 0.05 has
  RMSE ~0.019 at n=256 (0.011 at 512), so do not interpret individual pairs, or bins of a single protein, from 256 samples.
- The 59/21-style confidence split is the most sample-sensitive output, but not because of n: ~2 proteins near the boundary swap
  between ANY two independent sample sets of 200-512 rollouts (the boundary proteins have Jaccard scores within 0.001-0.002 of each other). 256 vs 512 vs 200 give the same
  split within that irreducible noise.
- Suggested: 512 for final numbers if compute is cheap (it halves pair-level noise vs 256); 256 is fine for exploration and for table/calibration
  claims; 1000 is not needed.

## Task 1: sample-count sufficiency

Proteins: 10 with 1000 samples (6asd_C, 3im3_A, 6fbz_B, 4mmj_A, 1lsl_A, 6uof_A, 1sei_A, 2op6_A, 3wur_B, 4zav_A; lengths 47-209) for
n in {64,128,256,512,1000}; all 30 proteins (512 each for the other 20) for n in {64,128,256} vs 512.

### a. Per-pair p_ij vs reference (mean over proteins; table `pair_deviation.parquet`)

| set, subset | n | RMSE | binomial expectation | mean max abs dev |
|---|---|---|---|---|
| 10 prot, all pairs, ref 1000 | 64 / 128 / 256 / 512 | 0.0128 / 0.0086 / 0.0058 / 0.0032 | 0.0126 / 0.0086 / 0.0056 / 0.0032 | 0.159 / 0.105 / 0.069 / 0.037 |
| 10 prot, p_1000>=0.05 | 64 / 128 / 256 / 512 | 0.042 / 0.028 / 0.019 / 0.0105 | 0.041 / 0.028 / 0.018 / 0.0105 | same as above |
| 30 prot, all pairs, ref 512 | 64 / 128 / 256 | 0.0122 / 0.0080 / 0.0047 | 0.0122 / 0.0080 / 0.0046 | 0.142 / 0.092 / 0.053 |
| 30 prot, p_512>=0.05 | 64 / 128 / 256 | 0.037 / 0.025 / 0.014 | 0.037 / 0.025 / 0.014 | |

Observed deviations match the binomial expectation to within a few percent, i.e. samples behave as iid draws (no excess variance). Worst single-pair
deviation among the 10 proteins: 0.12 at n=256, 0.05 at n=512.

### b. Calibration curves (`calibration_by_n.parquet`, `calibration_deltas.parquet`; figures `calibration_by_n_{md,exp}_pooled`)

10 proteins, pooled weighting, max over the 13 bins of |change vs n=1000|, and the protein-bootstrap 95% CI half-width at n=1000 in the same bin:

| n | max abs d(mean p) | max abs d(y_MD) | max abs d(y_exp) | max over bins of change / CI half-width (MD; exp) |
|---|---|---|---|---|
| 64 | 0.0076 | 0.029 | 0.028 | 0.82; 0.55 |
| 128 | 0.0083 | 0.037 | 0.055 | 0.50; 0.84 |
| 256 | 0.0029 | 0.036 | 0.027 | 0.44; 0.79 |
| 512 | 0.0014 | 0.015 | 0.027 | 0.29; 0.42 |

The largest changes occur in the sparse high-p bins (about 100 pairs per bin) where the CI half-width is 0.03-0.12, so the n effect is always smaller
than protein-sampling uncertainty (ratio <1), and in the well-populated bins (p<0.3) it is <0.004 absolute, ratio <0.45. For n=256 the changes
are 0.1-4% of the CI half-width in most bins. All 30 proteins, 256 vs 512: max d(y_MD)=0.022, d(y_exp)=0.028, ratio up to 0.64/0.72 (bins with ~100 pairs).
Note part of the change in a bin is bin-membership churn (pairs near an edge change bins as p_n moves), which is also Monte-Carlo noise.

### c. Brier metrics (per-protein mean; `metrics_by_n.parquet`, `metrics_paired_diff.parquet`)

10 proteins, values (plug-in; bias-corrected in parentheses where different) and protein-bootstrap 95% CI at n=1000:

| metric | n=64 | 128 | 256 | 512 | 1000 | CI at 1000 |
|---|---|---|---|---|---|---|
| Brier vs MD, all pairs | 0.00953 (0.00934) | 0.00935 | 0.00928 | 0.00922 | 0.00920 | [0.0060, 0.0132] |
| Brier vs MD, f>0 pairs | 0.1169 (0.1156) | 0.1157 | 0.1156 | 0.1156 | 0.1155 | [0.087, 0.146] |
| Brier vs experimental | 0.0094 (0.0092) | 0.0093 | 0.0093 | 0.0092 | 0.0092 | [0.0053, 0.0157] |
| BSS vs exp (protein clim.) | 0.373 (0.386) | 0.382 | 0.384 | 0.388 | 0.389 | [0.18, 0.61] |
| BSS vs MD, all | 0.332 (0.345) | 0.345 | 0.348 | 0.351 | 0.351 | [0.16, 0.54] |
| BSS vs MD, f>0 | 0.315 (0.323) | 0.321 | 0.322 | 0.322 | 0.323 | [0.19, 0.44] |
| REL (exp) | 0.00070 | 0.00060 | 0.00050 | 0.00040 | 0.00040 | [0.0002, 0.0008] |
| RES (exp) | 0.0063 | 0.0063 | 0.0062 | 0.0062 | 0.0062 | [0.0034, 0.0092] |
| UNC (exp / MD) | 0.0151 / 0.0142 | | | | | |

Paired bootstrap of (metric_n - metric_1000) over the 10 proteins (diff and whether the 95% CI excludes 0):

- n=256: Brier-MD(all) +0.00004 (CI [+0.00001,+0.00008], excludes 0 - a real but negligible plug-in bias; bias-corrected: +0.00000, CI [-0.00002,+0.00003]);
  Brier-MD(f>0) +0.00018 (CI [-0.00019,+0.00049]); Brier-exp +0.00007 ([-0.00001,+0.00019]); BSS-MD(all) -0.0028 (excludes 0; corrected -0.0003, includes 0);
  BSS-exp -0.0049 ([-0.0099,+0.0006]); REL(MD) +0.00003 (excludes 0, REL carries plug-in O(1/n) bias and is not corrected); everything else includes 0.
- n=512: all differences |d Brier| <= 0.00012, all CIs include 0 (BSS shifts <= 0.0008).
- n=64 and 128 show clear plug-in bias: e.g. BSS-exp -0.016 at n=64 (-0.0037 corrected); n=128 -0.007.
- The finite-n bias in Brier-MD(all) is E[p(1-p)]/n ~ 0.00006 at 256 (0.6% of the value, ~1% of the CI width).

All 30 proteins (n vs 512; values: Brier-MD(all) 0.00949/0.00948 at 256/512, Brier-MD(f>0) 0.1741/0.1741, Brier-exp 0.00925/0.00923,
BSS-MD(f>0) 0.0875/0.0878): paired 256-512 differences all have CIs including 0 (Brier-MD(all) +0.00001 [-0.00002,+0.00003]; Brier-exp +0.00002 [-0.00001,+0.00006];
BSS-MD(f>0) -0.0004 [-0.0022,+0.0017]). The same 256-512 paired test restricted to the 10 pilot proteins gives the same conclusion.

### d. Confidence score (mean pairwise Jaccard), `jaccard_scores.parquet`, `jaccard_stability.parquet`

repro375 caps the Jaccard at the first 200 rollouts (J200); we also compute J256, J512, J1000 and disjoint-block versions (J200 on samples 0-199 vs 200-399).
Split = lowest round(21/80 * P) proteins are "least confident" (8 of 30; 3 of 10).

- Score stability is excellent: between-protein SD of J200 is 0.181; SD of a score from independent 200-blocks is 0.0054 (split-half reliability ~ 0.999).
  Spearman of J200 vs J256 / J512 on 30 proteins: 1.000 / 0.999; RMSE 0.002 / 0.005. On the 10 pilot proteins vs J1000: Spearman 0.988, RMSE 0.010 (J200), 0.003 (J512 vs J1000).
- Split membership (8 low of 30): J200 vs J256 differs for 2 proteins, J200 vs J512 for 0, J256 vs J512 for 2; the noise floor (J200 block a vs block b; J256 block a vs b) also gives 2 switches.
  So the switches are the unavoidable boundary effect: the 8th and 9th lowest scores differ by only 0.0009 (J200), a dense cluster (0.035-0.037) of 6fbz_B, 4hwx_A, 6fub_B
  and neighbours, far below the sampling SD of the score (0.005). Pilot10 (3 low): 2 switches between most versions (again a boundary tie), 0 between J200-J256 and J512-J1000.
- Capping at 200 therefore costs nothing detectable relative to 1000; and the proteins that switch have near-identical Brier behaviour by construction (adjacent scores).

## Task 2: fp32 vs bf16 (6fbz_B, 1sei_A, 4zav_A; 256 fp32 samples each)

Null: 200 random disjoint 256-vs-256 splits of the 1000 bf16 samples (`fp32_null.parquet`). Statistic z2 = mean over pairs of (p1-p2)^2 / [pbar(1-pbar)(2/256)], which is ~1.00
for two independent draws from the same distribution (null mean 1.001-1.003).

Important: fp32 sample k and bf16 sample k share the RNG seed and remain correlated (mean Jaccard between matched rollouts 0.40 / 0.76 / 0.33 vs 0.035 / 0.51 / 0.09 for
mismatched ones, for 6fbz_B / 1sei_A / 4zav_A). Hence fp32 vs the FIRST 256 bf16 samples is not an independent comparison (z2 = 0.62 / 0.56 / 0.78 < 1: too similar, as expected for coupled streams).
The valid test is fp32 vs bf16 samples 256-511 (independent seeds).

| protein | fp32 vs bf16[256:512]: p RMSE | null RMSE mean (sd), P(null>=obs) | z2 (null) | z2 P(null>=obs) | mean contacts/rollout fp32 / bf16[256:512] / bf16 all | KS p (tokens; contacts) vs bf16 all |
|---|---|---|---|---|---|---|
| 6fbz_B (81 aa) | 0.0106 | 0.0110 (0.0004), 0.87 | 0.956 (1.001) | 0.93 | 49.2 / 47.9 / 47.4 | 0.46; 0.46 |
| 1sei_A (130 aa) | 0.0069 | 0.0064 (0.0003), 0.045 | 1.037 (1.003) | 0.20 | 127.0 / 127.0 / 126.7 | 0.78; 0.94 |
| 4zav_A (209 aa) | 0.0079 | 0.0080 (0.0003), 0.52 | 0.993 (1.002) | 0.71 | 200.6 / 206.1 / 204.2 | 0.35; 0.35 |

- Rollout length and contact count: means within ~1 SD/sqrt(256) of bf16; KS tests vs the pooled bf16 samples are all non-significant (p 0.35-0.94); finished fraction is 1.0 for all.
  (4zav_A fp32 vs bf16[256:512] KS p=0.06-0.07 reflects that this bf16 block itself is 10 tokens longer than the bf16 first block, i.e. noise.)
- Jaccard diversity: fp32 0.0346 / 0.5108 / 0.0922 vs bf16 first-256 0.0352 / 0.5089 / 0.0962, second-256 0.0362 / 0.5257 / 0.0903, all-1000 0.0360 / 0.5191 / 0.0962: fp32 lies inside the bf16 block-to-block spread.
- Calibration / Brier (fp32 minus bf16[256:512]; null SD in parentheses; no difference is outside ~1.3 null SD):
  Brier-MD(all) -0.00007 (0.00007), -0.00002 (0.00004), +0.00001 (0.00006) for 6fbz_B/1sei_A/4zav_A (all rows in `fp32_comparison.parquet`); Brier-MD(f>0) -0.00015 (0.0002), -0.0006 (0.0007), -0.00005 (0.0022);
  Brier-exp +0.00005 (0.00009), -0.00007 (0.00005), -0.00002 (0.00006); REL(exp) differences all inside null (two-sided P 0.24-0.71).
  Calibration overlay: `plots/checks/fp32_vs_bf16.png`.
- Conclusion: **no detectable shift from bf16 beyond Monte-Carlo noise** on these 3 proteins. The only nominally significant item is 1sei_A p RMSE (P=0.045, 1 of ~18 tests, z2 and all other
  stats are in-null), which is consistent with chance. Power is limited: 3 proteins x 256 samples detect only fairly large effects (z2 SE 0.014-0.04, i.e. a systematic per-pair shift of ~0.2-0.3 binomial SDs; mean-contact-count SE 0.7-1.4%). A small numerical difference could exist below that level, but it is below what moves Brier at the ~1e-4 level.

## Caveats

- Only 10 proteins have 1000 samples and all are short (47-209 aa; fp32 check covers 81-209 aa); the 20 others have 512. Longer proteins (up to 380 aa among the 30, ATLAS up to ~ 400+) have more pairs
  and longer rollouts; per-pair binomial noise is independent of length, but whether rollout diversity behaves the same cannot be verified here.
- Nested subsets share samples; paired "n vs 1000" CIs and deviations understate the error at n near the reference. The binomial expectation (matched here) and independent-block Jaccard comparisons
  are the unbiased cross-checks.
- Calibration max-over-bins ratios are noisy maxima over 13 bins; high-p bins contain only ~100 pairs.
- fp32 comparisons use only T=1 and 3 proteins; the seed-matched coupling means "fp32 vs first 256" must not be used as evidence (it understates differences).
- REL/RES are plug-in (the repo only implements a bias-corrected Brier); REL has a small positive O(1/n) bias that explains its n-dependence.
- With the 30-protein set, the 59/21 split maps to 8/22 by proportion (21/80); the actual 80-protein split was not tested.
