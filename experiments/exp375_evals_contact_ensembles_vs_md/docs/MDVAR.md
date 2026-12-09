# Variation of contact maps in ATLAS MD, and comparison with MarinFold rollouts

Reproduce: `uv run python -m exp375.dataset md-frames --split pilot30 [--workers 4]` then
`uv run python -m exp375.mdvar --split pilot30` (outputs `data/mdvar/{per_protein,lag_jaccard,pairs_variable}.parquet`,
`mdvar.json`, `REPORT.md` (all numbers + per-protein table), `plots/mdvar/*.png|pdf`). Tests: `tests/test_mdvar.py`.
Other splits write to `data/mdvar_{split}/`, `plots/mdvar_{split}/` (rollout parts only where `raw_samples/T1.00/{pid}` exists, i.e. pilot30).

## 1. Data: per-frame maps (`data/reference_md_frames/{pid}.npz`)

Recomputed with exactly the pipeline and frame selection that produced `data/reference_md` (`compute_md` -> `compute_md_frames`): the 3 replicate
xtc files (taken from the analysis zips already retained in `data/raw/atlas/entries/{pid}/`; no re-download was needed), t=0 frame dropped, every
5th production frame (5,10,...,1000 -> 0.5 ns spacing, 200/replicate, 600 total, ordered R1,R2,R3), pyconfind via `contacts_v1.parse.analyze_structure`
(degree >= 0.001, j-i >= 6, native residues), model-sequence index space.

Layout: `pairs` int32 [K,2] = union of all pairs seen in any frame (sorted by i*L+j); `packed` uint8 [600, ceil(K/8)] = `np.packbits(M, axis=1)`
(`np.unpackbits(packed, axis=1, count=K)`); `replicate` int8 [600]; `time_ns` float32; `frame_index` int32 (production frame number); `length`.
JSON sidecar: provenance, source-zip sha256, npz sha256, verification, timings. Loader: `exp375.dataset.load_md_frames`. Writes are atomic; a protein
with a sidecar is skipped (idempotent, `--force` to redo). Size: ~1 MB for all of pilot30 (compressed).

Verification: for every protein, the frame mean of the saved matrix reproduces the stored `freq` of `data/reference_md` with identical pair support
and **max |diff| = 0.0** (bitwise, float32) for all 30 pilot30 proteins (the `verify_vs_reference_md` field of each sidecar; `logs/md_frames_*.log`).

Timings (4 workers, M-series laptop, no download): 7 s (L=41) to ~80 s (L=380); pilot30 total ~40 min wall including contention with other jobs (sum of per-protein times in
`logs/md_frames_pilot30.log`), table80: see section 6.

## 2. Metrics

* contacts/frame; f_ij = frame mean over the union U of pairs; **stable** f>=0.9, **variable** 0.1<=f<0.9, **rare** 0<f<0.1 (shares are of the union U, i.e. of pairs ever in contact).
* Jaccard of frame contact sets (|A∩B|/|A∪B|): all 600x600 frame pairs; within replicate vs between replicates; within replicate at lags 1..199 frames (0.5-99.5 ns).
* Clusters: average-linkage hierarchical clustering on 1-J, cut at distance 0.3/0.4/0.5 (headline 0.4 = average J>=0.6 inside a cluster; **ad hoc** - 0.4 was chosen
  because the typical frame-to-frame J is ~0.6, so smaller cuts return ~one cluster per frame (median 297 clusters at 0.3), a larger cut one cluster). We also report the
  number of clusters holding >=5% of frames. Treat cluster counts as a qualitative descriptor only.
* Experimental map = `data/reference` (ATLAS start structure); Jaccard vs every frame.
* Two extra diagnostics: Jaccard on pairs with f>=0.1 only ("core"); and a null where frames are independent Bernoulli(f_ij) draws (keeps marginals, destroys correlations).
* Rollouts: `raw_samples/T1.00/{pid}`, first 256 samples (read only), pairs restricted to the same eligible universe (j-i>=6, resolved). Rollout-to-rollout Jaccard = mean over all
  256x256 off-diagonal pairs (empty-vs-empty pairs excluded); p_ij = fraction of the 256 rollouts containing the pair.
* Difficulty proxies: mean rollout precision vs the experimental map (per protein) and the ATLAS AF2 mean pLDDT (also length).
* Correlations: Spearman; partial = rank-residual (regress ranks on ranks of covariates, correlate residuals); 95% percentile CIs from 2000 protein bootstrap resamples (n=30). Pooled per-pair
  Spearman uses 1000 protein-cluster resamples.

## 3. Results, pilot30 (30 proteins, medians [IQR] unless stated; full tables in `data/mdvar/REPORT.md`)

* **Contact maps vary a lot frame to frame under contacts-v1.** Median MD frame-to-frame Jaccard 0.59 [0.54, 0.64] (mean 0.54, CI 0.48-0.59); adjacent frames (0.5 ns) 0.69;
  after 100 ns 0.55; between replicates 0.57 vs within 0.62 (small replicate effect for most proteins; large for the flexible, partly-unfolding ones: 6asd_C J=0.11, 6fbz_B 0.13, 1jyo_F 0.17,
  3im3_A 0.25 where replicates sit in different states, see the block structure in `plots/mdvar/jaccard_heatmaps.png`).
* **Composition of the ever-in-contact set**: stable 14%, variable 35%, rare 51% (pooled 13/33/54%). Rare pairs (f<0.1) are the pyconfind 0.001-degree fringe. Dropping them raises J only to 0.62.
  Consequently a large part of the J ceiling of ~0.6 is *threshold noise*: frame-to-frame J is essentially equal to that of independent Bernoulli(f_ij) frames (0.588 vs 0.589 median), i.e. beyond the
  marginals there is little persistent pair-correlation structure measurable by J, apart from the short-lag excess (0.69 at 0.5 ns) and the replicate effect in flexible proteins.
* **Experimental start map vs frames**: Jaccard(exp, frame) median 0.59, essentially the same as frame-to-frame J (per-protein difference -0.002 +- 0.02): the start structure is no better a descriptor of a
  frame than another frame is.
* **Clusters**: at cut 0.4: median 10.5 clusters (IQR 3-74), median 2 clusters with >=5% of frames; at 0.5: 1. At cut 0.3 the median is 297 clusters (near one per frame), because of the fringe noise.
* **Flexibility and length**: Spearman(avg_RMSF, MD J) = -0.52 (CI -0.78, -0.12), controlling for length -0.51; with the share of variable contacts -0.70 (-0.89, -0.38) (the variable share also rises with length: +0.61 (0.33, 0.80); not disentangled further). Rigid stratum median J 0.60 vs flexible 0.56. Cluster count mostly scales with length (rho 0.74).
* **MarinFold rollouts (T=1, 256)**: rollout-to-rollout Jaccard median 0.095 [0.035, 0.31] (mean 0.19, CI 0.13-0.25), i.e. median 0.24 x the MD frame-to-frame J; it is **bimodal**: 12/30 proteins >0.25 (0.27-0.53) and 16/30 <0.1 (near-random scatter between rollouts). Rollouts contain 1.19x (mean 1.25, CI 1.17-1.33) as many contacts as an MD frame (ratio median across proteins). Jaccard(rollout, MD frame)
  median 0.12; rollout precision vs experimental map 0.19 [0.07, 0.50]. The model is therefore *more* variable than MD for most proteins (on identical contact definition), and never less variable than the
  MD at the protein level (no point above the diagonal in `rollout_vs_md_jaccard.png`).
* **Does rollout spread track MD flexibility?** (aleatoric/epistemic question). Mostly no, and the sign depends on the difficulty control:
  * rollout J vs MD J: rho +0.25 (-0.08, 0.53) uncontrolled; controlling for rollout precision vs exp: -0.48 (-0.73, -0.05); controlling for pLDDT: +0.24 (-0.07, 0.53); for length +0.25.
    Rollout J vs avg_RMSF: -0.21 (-0.54, 0.17) raw; +0.37 (-0.08, 0.65) controlling for precision.  Rollout J is dominated by whether the model "knows" the fold (precision), not by MD flexibility;
    since precision and rollout J are strongly coupled mechanically (a consistent wrong fold has high J and low precision, and vice versa) the precision-controlled partial correlations are unstable and should
    be read as "no evidence for a positive relationship", not as a negative effect.
  * per-protein share of variable MD contacts vs rollout spread (p(1-p)) on those pairs: +0.25 (-0.13, 0.59) raw, -0.03 (-0.47, 0.49) controlling for precision+length.
  * mean p(1-p) on MD-variable minus MD-stable pairs: -0.004 (CI -0.022, 0.016): the rollouts are not more undecided on MD-variable pairs than on MD-stable pairs.
  * per-pair, MD-variable pairs only (4887 pairs, 30 proteins): pooled Spearman(p, f) = 0.26 (0.18, 0.36); per-protein median 0.28 [0.14, 0.48]. So p_ij carries some information about f_ij within the variable set; we did not test what drives it (e.g. sequence separation or burial), and it is not a significant protein-level relationship with flexibility.
  Bottom line (n=30, wide CIs): rollout spread is not explained by MD flexibility - a small positive association (rho ~0.25-0.4, CIs include 0) appears only without controlling for difficulty, and disappears or flips
  sign once difficulty is controlled. There is no evidence that the model's rollout diversity is "calibrated aleatoric uncertainty" about MD flexibility.

## Correction to section 3 (2026-11-16)

Section 3 reads the match between frame-to-frame Jaccard and the independent-Bernoulli null (0.588 against 0.589)
as a sign that much of the variation is threshold noise. That reading is not supported. Mean Jaccard depends
almost only on the per-pair frequencies f_ij, so the null matches for any dynamics that has the same f_ij. The
comparison cannot separate noise from motion.

Two other numbers in the same table can. Frames 0.5 ns apart overlap by 0.69 and frames 99.5 ns apart by 0.55, so
contacts persist. Frames of one replicate overlap by 0.62 and frames of different replicates by 0.57, so each
replicate settles into slightly different contacts. Read the MD variation as real and modest. The share of it that
comes from the permissive degree threshold is not measured here (see the caveat on contact definition below).

## 4. Caveats

* **Frame subsampling and reconstruction**: 3 x 200 frames at 0.5 ns spacing out of 3 x 1000 (100 ps); the original "600 frames" selection is unknown. Adjacent-frame J (0.69) shows non-trivial autocorrelation, so effective sample size is below 600;
  f_ij has binomial + autocorrelation error, especially for pairs with f near 0.1/0.9. Replicate = 100 ns only; slower dynamics are invisible.
* **Contact definition sensitivity**: degree >= 0.001 is extremely permissive (51% of ever-in-contact pairs are rare). The J ceiling ~0.6 and the near-identity with the independent-Bernoulli null are largely a consequence of this threshold plus MD thermal fluctuation of side-chain
  packing; a threshold of 0.01-0.1 or a distance cutoff would give higher J. Only binary maps are stored, so threshold sensitivity could not be tested (the degrees would need to be saved; costs one re-run). The stable/variable/rare cut points (0.9/0.1) are conventional, not derived.
* Union denominators: shares of stable/variable/rare are of the union U which grows with sampling time/length; bigger proteins have more rare pairs.
* Cluster counts are cut-dependent (section 2); do not over-interpret.
* Rollout statistics: only 256 samples; unfinished/truncated rollouts are included (finished fraction in `per_protein.parquet:rollout_finished_frac`); rollout contacts come from a generative model, MD contacts from physics, and rollouts are not constrained
  to be one conformation, so Jaccard of rollouts mixes aleatoric-looking and epistemic spread. We cannot separate them; this analysis only shows that the amount of spread does not align with MD flexibility.
* n=30 and the proteins are a *reconstruction* of the original pilot (see DATASET.md); the stratification (rigid/flexible by avg_RMSF median; easy/hard by AF2 pLDDT) is ours. Single run of the sampler at T=1.
* ATLAS MD contains the full chain (including terminal tails/tags) and modelled gaps; flexible termini drive some low-J proteins.
