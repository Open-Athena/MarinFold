# Summary slides — exp: is MarinFold's conformational ensemble aleatoric or epistemic? (contact ensembles vs MD)

<!-- Feeds plots/summary.pdf via build_summary.py.
     One `## ` heading per slide; body text becomes the slide.
     Keep this current as the experiment progresses. -->

## What we're doing

When MarinFold rollouts disagree about the contacts of a protein, is the spread aleatoric (the protein really takes several conformations) or epistemic (the model does not know the one structure)?

We compare the contacts in sampled rollouts with the contacts in ATLAS molecular dynamics (MD) frames, for 30 proteins. Both use the contacts-v1 definition (pyconfind degree >= 0.001, sequence separation >= 6).

Setup: model contacts-v1-exp277-m2-p06-full-epoch-1.5B at step 266344. T=1, top-p=1, top-k=0. 256 to 1000 rollouts per protein. 600 MD frames per protein. One MacBook Air (Apple M5), about 23 hours of generation.

## Why

Training documents hold one static structure each. Nothing in training shows conformational spread, so the hypothesis is that the spread is mostly epistemic.

The answer decides what to do next: probe the ensemble for physical structure (Phase 4 of issue #375), or fine-tune on MD documents (#376).

## Result 1: the spread is mostly epistemic

Two MD frames of one protein share a median 59% of their contacts. Two rollouts share a median 10%. No protein has rollouts that agree more than its MD frames.

The spread does not follow flexibility. MarinFold is no more uncertain about contacts that vary in MD than about contacts that are stable in MD (difference -0.004, CI -0.022 to 0.016).

With rollout precision held fixed, rollout overlap has no positive relation with MD overlap (partial Spearman -0.48, CI -0.73 to -0.05). Rollout overlap follows accuracy (Spearman 0.95 with rollout precision).

Plots: mdvar/rollout_vs_md_jaccard.png, mdvar/p_vs_f_variable_pairs.png.

## Result 2: calibration is good across rollouts, not within one

Across rollouts, the contact frequencies are well calibrated at T=0.7, mildly underconfident at T=1 and clearly underconfident at T=1.3.

Within one rollout, the model trusts its own earlier contacts too much. When half or more of the earlier contacts are correct, an implied probability of 0.99 is right 88 to 93% of the time. When fewer than a quarter are correct, it is right 25% of the time. That case covers 53% of written contacts.

Likely cause: in training, the earlier contacts of a document are always true. In a rollout, they are the samples of the model.

Plots: calibration_ci/calibration_two_level_exp_pooled.png, stepcalib/reliability_by_prefix_precision.png.

## Result 3: confident rollouts are more accurate

Contacts come in random order. Precision is 0.27 in the first tenth of a rollout and 0.27 in the last tenth.

The model grows more confident through a rollout: the mean token log-probability goes from -2.50 nats over the first 5% to -2.07 nats over the full rollout.

Rank the rollouts of a protein by mean log-probability. Over the first 10%, the top quarter has 31% of contacts correct and the bottom quarter 25% (Spearman 0.34). Over the whole rollout, the figures are 33% and 24% (Spearman 0.48). Both hold in 29 of 30 proteins.

The most confident rollout sits at about the 76th percentile of the precision of its protein. It does not find the best rollout: 0.36 against 0.46. Agreement with the other rollouts ranks better than the log-probability (Spearman 0.67).

Plots: steps/precision_vs_position.png, steps/token_curves.png, steps/prefix_prediction.png.

## What did not reproduce

The Brier table of the first run (issue comment of 2026-11-05, 80 proteins) is not reproduced. MarinFold scores 0.174 here (CI 0.146 to 0.203) against 0.104 there. The experimental-structure baseline matches: 0.147 against 0.149.

The 30 proteins here are a seeded reconstruction, because the first protein list was not available. Subsets move MarinFold between 0.14 and 0.21, and no subset reaches 0.104. The protein list of the first run would settle it.

Plots: brier_diag/scatter_marinfold_vs_exp.png, brier_diag/forest_subset_means.png.

## Limits and open items

One temperature (T=1) for the MD comparison and the step-wise analyses. A permissive contact definition: half of the pairs ever in contact are in under 10% of MD frames. 100 ns per MD replicate.

The upstream transformers backend does not turn top-k off for top_k=0: the transformers default of 50 applies. This run calls generate() directly with top_k=0.

Not run: mdCATH, Phase 4, a stricter contact threshold, more than 30 proteins. The rollouts are local and not yet in the HF bucket.

The decision between Phase 4 at about 300 proteins and MD-document fine-tuning (#376) is open.
