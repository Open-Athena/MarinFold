---
marinfold_experiment:
  issue: 387
  title: 'exp: ESM contact heads through Helico on 305 FoldBench monomers'
  kind: evals
  branch: exp387/esm-contact-helico
---

# exp: ESM contact heads through Helico on 305 FoldBench monomers

[Issue #387](https://github.com/Open-Athena/MarinFold/issues/387).
This experiment adds two ESM contact-head comparisons to standalone versions
of the blog's Figure 3 (contacts) and Figure 5 (structures). It does not edit the blog.
An additional **ESM-C 600M head trained on native ConFind** extends the Figure 3
comparison below: precision at L/2 is **50.66%**, versus **47.46%** for the
ConFind-trained ESM2 head.

## Question

How accurately does Helico fold the same 305 natural FoldBench monomers when
conditioned on L/2 contacts from a released protein-language-model contact head?
Does refitting that head to native-amino-acid ConFind contacts help?

## Model choice

The inspected [ESM-C implementation](https://github.com/Biohub/esm/blob/43b4548b86762edfa747b07d5f440aad3c33acee/esm/models/esmc/model.py)
exposes embeddings and attention weights but no released contact head. We use the
requested fallback, **ESM-2 650M** (`esm2_t33_650M_UR50D`, fair-esm 2.0.0), for both
arms. Its [released readout](https://github.com/facebookresearch/esm/blob/main/esm/modules.py)
is logistic regression over all 33×20 symmetrized, average-product-corrected
attention channels. Both arms share the same frozen backbone; only the
**660 coefficients and one intercept** differ.
The absence of a released ESM-C contact head does not prevent fitting one from
scratch. The ESM-C extension uses its exposed attention weights and is described
in the dedicated section below.

## Fixed protocol

The cohort is exactly Figure 5's **305 natural proteins**, comprising 95 eval-val
and 210 eval-test proteins. Membership and baseline data are pinned to exp325
revision `3638d62950494ad584e2e00817992f0e3cc2f423`. ESM receives the original full
FoldBench sequence. Exp14's bidirectionally verified mapping translates positions
to Helico's resolved-residue sequence; the 210 archived test mappings are checked
independently. Contact correctness never enters ranking.

Eligible pairs have sequence separation at least six in both coordinate systems.
Filter before ranking/truncation, use a stable descending score sort, and retain
**exactly floor(L/2)** distinct positive contacts, where L is the full sequence
length. Every other pair remains unknown, never absent. All 610 maps pass this
check before Helico runs.

Helico is pinned to source `b10385d736673c81b10e70d1099962af6f2573c0` and
`contacts-msafree-01-step-6000.pt`, SHA-256
`779d540e5bb45cd26bb970188da2f1937ed3079942923a1356c29d06f20fe644`.
As in Figure 5: no MSA, six recycles, seed 42 reset per map, three diffusion
samples, highest `ranking_score` selects one structure. The original Helico atom
matching and GDT-TS, lDDT, TM-score, and Cα RMSD implementations score every sample.
Means weight proteins equally; intervals use 10,000 protein-bootstrap draws
(seed 387). Differences are paired within protein.

## Training the new head

**256 training and 64 validation proteins** come from exp222's deduplicated PDB
monomers: X-ray structures at resolution ≤3 Å, 80–512 resolved residues, released
by 2021-09-30. Deterministic hash order selects one protein per RCSB 40% sequence
cluster. Exclusions cover all 333 scorable FoldBench entries, shared 40% clusters,
and MMseqs2 hits at ≥30% identity with ≥80% coverage of both sequences. The latter
search rejects three of 640 candidates. Training/validation clusters are disjoint.
This screens the supervised head's data; it does not claim to remove homologs
from ESM-2 pretraining.

Labels are recomputed from isolated chains with **pyconfind 0.6.0,
`native_only=True`, degree strictly >0.001, sequence separation ≥6**.
Native-only restricts amino-acid identity while sampling rotamers; it does not
mean using only the deposited sidechain conformation. Geometry settings: contact
distance 3 Å, dcut 25 Å, clash distance 2 Å. Modified residues use MarinFold's
canonical identities, such as MSE→MET.

Each protein contributes 4,096 uniformly sampled pairs: 1,048,576 training and
262,144 validation examples. Standardization uses training statistics only.
AdamW fits a new logistic readout for 2,000 steps (learning rate 0.01, weight
decay 0.01, batch 8,192). Independent validation BCE, checked every 100 steps,
selects **step 200**, with BCE **0.0369274**. FoldBench never selects a checkpoint
or hyperparameter. The full recipe was fixed before inspecting its predictions.

[W&B run](https://wandb.ai/open-athena/MarinFold/runs/1eti9zgt):
`exp387-esm2-650m-confind-head-seed387`, retained step 200.
Measured GPU feature extraction across 320 proteins totals 13.94 seconds;
the optimization loop takes 2.21 seconds. These exclude process startup,
model loading, preparation, serialization, and W&B setup; timing CSVs record
model loading separately.

## Results

All **305 proteins, 610 contact maps, and 1,830 structures** completed. Structure
metrics below use the confidence-selected sample, with equal weight per protein.

| Contacts supplied to Helico | GDT-TS | lDDT | ConFind precision at L/2 |
|---|---:|---:|---:|
| Released ESM-2 head | **0.488763** | **0.635628** | 0.474834 |
| New ConFind head | **0.492423** | **0.634371** | 0.474360 |
| MarinFold, archived Figure 5 baseline | 0.478342 | 0.622523 | — |
| No contacts, archived Figure 5 baseline | 0.150016 | 0.362709 | — |

The refitted-minus-released paired difference is **+0.003660 GDT-TS**
(95% interval **[−0.010853, +0.018576]**) and **−0.001258 lDDT**
([−0.007424, +0.004793]). Contact precision changes by **−0.000474**
([−0.005605, +0.004640]). None shows a clear benefit from refitting.

Relative to MarinFold, the released head changes GDT-TS by +0.010421
([−0.014096, +0.034436]) and lDDT by +0.013106 ([+0.001230, +0.024994]).
The new head changes GDT-TS by +0.014081 ([−0.008616, +0.036741]) and lDDT
by +0.011848 ([−0.000118, +0.023824]). These intervals describe variation
across proteins for fixed predictions, not repeated-seed uncertainty; secondary
comparisons are descriptive and not adjusted for multiple testing.

![Standalone Figure 5 with both ESM contact heads](plots/figure5_esm_contact_heads.png)

For the **14 Neff<10 proteins**, released / refitted / MarinFold GDT-TS is
**0.220344 / 0.246468 / 0.284615**; lDDT is 0.431316 / 0.446858 / 0.466981.
The refit's GDT-TS change is +0.026123, with a wide interval
[−0.056007, +0.113096]. Released/refitted contact precision is
0.261048 / 0.259402. This small stratum does not establish a refitting gain.

![Low-depth subset](plots/figure5_esm_low_neff.png)

The 95 eval-val proteins give released/refitted GDT-TS 0.500739 / 0.503898;
the 210 eval-test proteins give 0.483346 / 0.487232. Full split, viral, and
raw-MSA-depth summaries and paired intervals are in `data/summary.csv` and
`data/paired_deltas.csv`.

On the independent 64-protein validation set, the refit lowers binary
cross-entropy from 0.052299 to 0.036927, but average precision changes from
0.335685 to 0.325184 (ROC AUC 0.938678 to 0.915203). The probability-loss
improvement does not translate into better ranking. These diagnostics are
post-training descriptions; they do not select a different checkpoint.

The [completed Modal run](https://modal.com/apps/open-athena/main/ap-zPsmRgGWcbNdRFAtTmuljx)
used H100 GPUs and 2.219 GPU-hours of measured pure Helico inference. Mean
inference per protein, including all three samples, was 13.32 seconds for the
released head and 12.86 seconds for the new head. The conservative pre-run
estimate was $41.31; this is not an invoice. Per-input timings and runtime
versions are saved. `total_seconds` includes model setup, inference, scoring,
and coordinate serialization but excludes initial input parsing/tokenization;
model setup is amortizable and is reported separately.

## Figure 3: contact prediction accuracy

The Figure 3 comparison uses the same 305 proteins and the exact published
**precision at floor(L/2)** protocol. Both residues must be resolved, with
separation ≥6 in the original full sequence. Saved ESM score matrices are
reranked with those rules; no new model inference or training is performed.
The native-ConFind truth threshold is >0.001; no ground-truth degree equals
0.001, so this agrees exactly with the archive's ≥0.001 rule.

| Predictor | Precision at L/2 | 95% interval |
|---|---:|---:|
| MarinFold | **0.716577** | [0.690649, 0.742676] |
| Sequence KNN | 0.541086 | [0.513006, 0.569833] |
| Released ESM-2 head | **0.474965** | [0.459418, 0.490277] |
| New ConFind head | **0.474599** | [0.457960, 0.491057] |

MarinFold exceeds the released head by **0.241612**, paired 95% interval
**[0.223720, 0.259267]**, and the new head by 0.241978
[0.224711, 0.258954]. Refitting changes precision by −0.000366
[−0.005603, +0.004615]. Thus, the large contact-precision advantage of MarinFold
does not translate into a comparable advantage in this Helico reconstruction
comparison. These results do not identify the cause: coverage, redundant
constraints, and the locations of errors are possible follow-up questions.

The focused comparison below shows **only the native-ConFind-trained ESM-2
head alongside all nine original Figure 3 baselines**. Every method uses the
same archived native-ConFind ground truth, 305-protein cohort, resolved-pair
universe, and floor(L/2) prediction budget. The refitted head scores **0.474599**
(95% interval [0.457960, 0.491057]). This view adds no distance-based metric.

![Figure 3 with the native-ConFind-trained ESM-2 head](plots/figure3_native_confind_head.png)

The earlier [two-head comparison](plots/figure3_esm_contact_accuracy.png) is
retained as part of the experiment record.

All nine original baselines are preserved. Structural predictors rank contacts
by predicted ConFind degree × pLDDT_i × pLDDT_j; MarinFold uses rollout consensus,
KNN uses transferred scores, and ESM uses the contact-head probabilities.
The plot uses the blog's 5,000 protein-bootstrap draws, seed 325 and sorted
protein IDs. All 45 published baseline means **and intervals** (nine methods,
five depth groups) reproduce within 1e-12. Every ESM candidate-pair and true-contact
count matches the corresponding Figure 3 count.

The Figure 3 precision is slightly different from the precision of contacts
actually supplied to Helico above. Helico additionally requires separation ≥6
after unresolved residues are removed. Removing that extra restriction changes
86 selected pairs across 35 proteins for the released head and 59 pairs across
29 proteins for the new head; the aggregate precision changes by less than
0.0003. The completed Helico run and its input maps are unchanged.

On the 14 Neff<10 proteins, MarinFold / released ESM / new ESM precision is
**0.394264 / 0.261048 / 0.259402**. Sequence KNN gives 0.034529.
The [low-Neff figure](plots/figure3_esm_contact_accuracy_low_neff.png) and
`data/figure3_summary.csv` also cover validation/test, viral/nonviral, all four
Neff tiers, and the five-protein raw-MSA<10 subset. Paired comparisons are in
`data/figure3_paired_deltas.csv`. Full selected pairs are published as
`figure3_ranked_pairs.csv.gz` alongside the public artifact bundle.

## ESM-C 600M with a new native-ConFind contact head

The additional arm freezes [ESM-C 600M](https://huggingface.co/biohub/ESMC-600M/tree/5e366569e675ad5ae3512f66bf0b53ffe80ee83e)
at revision `5e366569e675ad5ae3512f66bf0b53ffe80ee83e`, using the official
Transformers 5.16.1 implementation in float32 with explicit attention output.
It symmetrizes and applies APC to all **36 layers × 18 heads = 648 channels**,
then fits a **649-parameter logistic readout**. ESM-C backbone weights remain
frozen throughout.

This is a controlled backbone comparison: the same 256 training and 64
independent validation proteins, exact same 1,310,720 sampled residue pairs and
native-ConFind labels, and the same optimizer, regularization, training length,
and independent-validation BCE selection as the ESM2 arm. Pair/label equality is
checked for every protein during extraction. Standardization uses training
features only. The protocol was saved before ESM-C feature extraction; no
FoldBench score selects a checkpoint or hyperparameter.

[W&B run](https://wandb.ai/open-athena/MarinFold/runs/c953dfc8):
`exp387-esmc-600m-confind-head-seed387-c953dfc8`, selected **step 1500**.
Validation BCE is **0.0343375** (ESM2: 0.0369274), AP **0.339473**
(ESM2: 0.325184), and ROC AUC **0.927041** (ESM2: 0.915203).
The optimization loop takes **2.15 seconds**. Measured training/validation
feature extraction totals **13.73 GPU-seconds**, and prediction on all 305
FoldBench proteins totals **15.82 GPU-seconds**, on an RTX A5000. These are
component timings, excluding downloads, startup, model loading, disk I/O,
analysis, and publication; per-input CSVs retain setup and total timings.

| Predictor | Native-ConFind precision at L/2 | 95% protein-bootstrap interval |
|---|---:|---:|
| ESM-C 600M, ConFind-trained head | **0.506642** | **[0.488880, 0.524613]** |
| ESM2 650M, ConFind-trained head | 0.474599 | [0.457960, 0.491057] |
| ESM2 650M, released head | 0.474965 | [0.459418, 0.490277] |
| MarinFold | 0.716577 | [0.690649, 0.742676] |
| Sequence KNN | 0.541086 | [0.513006, 0.569833] |

All methods use the **same 305 proteins, exact archived native-ConFind truth,
resolved original-sequence pairs at separation ≥6, and floor(full L/2) budget**.
ESM-C improves over the matched ESM2 head by **3.204 percentage points**,
paired 95% interval **[2.340, 4.047]**, but remains 20.994 points below MarinFold
and 3.444 points below sequence KNN. This is one seed and one fixed head recipe;
bootstrap intervals quantify protein sampling, not training-seed uncertainty.

![Figure 3 with native-ConFind-trained ESM-C and ESM2 heads](plots/figure3_esmc_native_confind_heads.png)

On the **14 Neff<10 proteins**, ESM-C gives **0.251808** [0.191418, 0.314959],
versus ESM2's 0.259402 and MarinFold's 0.394264. The overall gain does not extend
to this small subset. Eval-val / eval-test precision is **0.490481 / 0.513953**;
viral / nonviral precision is 0.409513 / 0.513095. The
[low-Neff plot](plots/figure3_esmc_native_confind_heads_low_neff.png),
`data/esmc_figure3_summary.csv`, and `data/esmc_figure3_paired_deltas.csv` preserve
the splits and intervals. The eval-test read is recorded in exp245's ledger.

Validation checks cover the ESM-C feature construction against independent
NumPy calculations, exact feature symmetry, frozen backbone parameters, and
agreement of eager versus SDPA hidden states (maximum difference 2.08e-6 on a
training protein). Independent Python pair enumeration/ranking reproduces all
305 saved precisions. Every score matrix is finite and symmetric, all prediction
hashes match, and all 45 original Figure 3 baseline means and intervals still
reproduce within 1e-12. Ten protocol/adapter tests pass.

This extension measures contact prediction accuracy. The Figure 5 Helico results
remain the two completed ESM2 arms; ESM-C-conditioned folding has not been run.
The saved ESM-C rankings include valid L/2 Helico conditioning pairs for a future
folding comparison.

## Independent audit of the surprising contact precision

**The 47.5% native-ConFind result reproduces. On the 8 Å Cβ target used in
ESM's official example, the released head reaches 78.3%.** Both numbers use the
same 305 proteins, the same fixed score matrices, and floor(full-sequence L/2)
predictions. The metric's contact definition explains the large numerical gap.
It does not make the Figure 3 ConFind comparison incorrect.

| Target definition | Released head, separation ≥6 | New head, separation ≥6 | Released head, separation ≥24 | New head, separation ≥24 |
|---|---:|---:|---:|---:|
| Native ConFind >0.001, corrected mapping | **47.493%** | 47.460% | 39.549% | 38.061% |
| Idealized Cβ <8 Å, official ESM geometry | **78.298%** | 69.534% | **67.357%** | 58.440% |
| Observed Cβ <8 Å, glycine uses Cα | 78.257% | 69.413% | 67.279% | 58.363% |

The released head's idealized-Cβ precision has a protein-bootstrap 95% interval
of **[76.24%, 80.35%]**. Its paired Cβ-minus-ConFind difference is **30.81
percentage points**, interval [29.73, 31.91]. At L/5, released-head Cβ precision
is 87.31% (separation ≥6) and 80.01% (≥24); those smaller budgets are diagnostics,
not changes to the L/2 Helico experiment. All audit means remain protein-macro
averages. The 78.3% Cβ result and MarinFold's 71.7% ConFind result are different
metrics and cannot be used as a direct model comparison.

![Independent contact-definition audit](plots/audit_contact_definitions.png)

The audit checks the model, scoring, ground truth, and training separately:

- **Independent official inference on all 305 proteins.** A fresh download of
  the official regression weights matches the loaded head exactly. Calling
  `model.predict_contacts()` directly, without the experiment's inference
  wrapper, reproduces every protein's archived Figure 3 precision exactly when
  scored with exp89's canonical scorer. Maximum score-matrix difference is
  **8.64e-7**; no unknown tokens, truncation, or BOS/EOS offset errors were found.
  Explicit standardized readout algebra also agrees on 16 deterministic
  proteins (maximum probability difference 3.18e-6).
- **All 305 native ConFind maps recomputed from the original evaluation CIFs.**
  All binary labels reproduce exactly under the archived sequence mapping.
  Helico's cleaned CIF copies alter two maps because of alternative-conformer
  handling; the audit therefore freezes and uses the original contact-evaluation
  structures. These preprocessing differences were not used in Figure 3's
  archived truth and do not explain its low ESM precision.
- **Independent residue numbering check.** Deposited mmCIF `label_seq_id`,
  verified against every amino-acid identity, exposes **22 misaligned residues
  among 81,014 positions, in 14 proteins**, caused by the shared sequence-only
  alignment around missing regions. Correcting those positions changes 28
  binary contact-pair labels in seven proteins. Released-head precision changes
  only from **0.474965 to 0.474926** (−0.0039 percentage points); the refit changes
  from 0.474599 to 0.474595. The original Figure 3 reproduction retains its shared
  archived labels; the audit figure uses deposited numbering. The blog is unchanged.
- **Independent distance labels.** The idealized Cβ construction matches the
  [official ESM notebook](https://github.com/facebookresearch/esm/blob/main/examples/contact_prediction.ipynb)
  to 8.9e-16 Å over 1,000 test backbones. Four resolved residues lack complete
  N/Cα/C coordinates; the matched ConFind and idealized-Cβ analyses both exclude
  them. The observed-Cβ check excludes 12 residues missing the required atom.
  These tiny candidate differences do not change the displayed ConFind result.
- **All training labels and the selected checkpoint checked.** Recomputed
  native-ConFind labels match all **1,310,720 sampled pairs across 320 proteins**.
  Training-only normalization statistics reproduce exactly, step 200 is the
  minimum recorded independent-validation BCE, and deterministic replay yields
  **bit-identical head coefficients and intercept**. No checkpoint or
  hyperparameter was selected using the audit results.

Of the released head's **22,529 ConFind-negative selected pairs**, **14,868
(66.0%) are positive Cβ contacts**. Among those, 7,088 involve glycine or alanine.
The native ConFind target here uses rotamer-mediated sidechain contacts and
excludes Cβ from the contact count; glycine/alanine lack sidechain atoms beyond
that point. Thus geometric proximity often does not satisfy this target.
These counts pool selected pairs; they are distinct from the protein-macro
precision averages above. Exact pair diagnostics are in the public audit archive.

The refit really does fail to improve ConFind ranking under this recipe, while
reducing Cβ precision from 78.3% to 69.5% (paired change −8.76 percentage points,
95% interval [−9.40, −8.18]). Its lower validation BCE demonstrates better
probability loss, not a better contact ranking. A more extensive head-training
study would need an independent validation objective suited to top-contact
ranking; this audit does not tune a replacement on FoldBench.

Audit sources and per-protein tables are `audit_official_esm.py`,
`audit_ground_truth.py`, `audit_training.py`, `analyze_audit.py`, and
`data/audit_*.{csv,json}`. `audit.tar.gz` publishes original evaluation CIFs,
fresh official predictions, recomputed contact degrees, the pinned canonical
scorer/ground truth, the official notebook, and selected-pair diagnostics.
Per-protein inference timings are in `data/audit_predictor_timings.csv`.

## Ground-truth contact counts and overlap

To compare contact density, count each unordered residue pair once on the
**same candidate universe for all three definitions**, using the audit's
deposited residue numbering. Requiring valid idealized and observed Cβ coordinates
leaves 81,000 residues across all 305 proteins (14 fewer than the resolved set).
There are 13,923,215 candidate pairs at sequence separation ≥6 and 12,560,646
at separation ≥24. These are total ground-truth contacts, before any L/2
prediction budget is applied.

| Definition | Total contacts, ≥6 | Mean per protein, ≥6 | Total contacts, ≥24 | Mean per protein, ≥24 |
|---|---:|---:|---:|---:|
| Native ConFind >0.001 | **85,150** | 279.18 | **60,484** | 198.31 |
| Idealized Cβ <8 Å | **188,940** | 619.48 | **131,188** | 430.12 |
| Observed Cβ <8 Å, glycine uses Cα | 187,442 | 614.56 | 129,797 | 425.56 |

Idealized Cβ yields **2.22 times** as many contacts as native ConFind overall
and **2.17 times** as many long-range contacts. At separation ≥6, the definitions
share 68,167 contacts, with 16,983 ConFind-only and 120,773 idealized-Cβ-only
contacts. Thus 80.1% of ConFind contacts satisfy the Cβ criterion, while 36.1%
of Cβ contacts satisfy ConFind; the sets are not nested. At separation ≥24,
47,458 contacts are shared, with 13,026 ConFind-only and 83,730 Cβ-only contacts.

The [per-protein counts and overlaps](data/audit_ground_truth_counts_common.csv)
preserve both separation ranges and candidate counts. These density diagnostics
do not alter Figure 3: its focused comparison retains the exact archived native
ConFind test labels and floor(L/2) budget for the retrained head and all nine
original baselines.

## Reproduction and artifacts

`uv.lock` pins local dependencies. `data/esm_provenance.json` records the ESM
backbone and released-head hashes. `data/training_manifest.csv` identifies all
training/validation structures and checksums. The selected head includes its
normalization statistics, tokenizer vocabulary/settings, and backbone identity.

- [Public inputs, predictions, all coordinates, source, tables, and figures](https://huggingface.co/buckets/open-athena/MarinFold/tree/data/exp387-esm-contacts-helico)
- [Trained head and tokenizer, step 200](https://huggingface.co/buckets/open-athena/MarinFold/tree/checkpoints/exp387-esm2-650m-confind-head-seed387/step-200)
- [ESM-C head and tokenizer, step 1500](https://huggingface.co/buckets/open-athena/MarinFold/tree/checkpoints/exp387-esmc-600m-confind-head-seed387-c953dfc8/step-1500)
- [Summary slides](plots/summary.pdf), [main figure PDF](plots/figure5_esm_contact_heads.pdf), and [low-depth figure PDF](plots/figure5_esm_low_neff.pdf)

`data/publication_manifest.json` records artifact sizes and SHA-256 hashes.
`data/code_provenance.json` records the reproduction-code snapshot and official
released-head parity check (maximum absolute error 3.87e-7). All 1,830 saved
structures are finite; all 610 stored conditioning maps are symmetric, have
exactly the requested contact count, and match their saved hashes. Eight protocol
tests cover the attention readout, mapping, selection, cohort checks, and
Figure 3's treatment of gaps in the sequence.

```bash
uv sync
uv run python prepare.py --source /path/to/exp325_evals_writeup_analysis \
  --blog-data /path/to/open-athena.github.io/scripts/marinfold/data
uv run python extract_training.py
uv run python train_head.py
uv run python validate_head.py
uv run python predict_contacts.py
HELICO_DRY_RUN=1 uv run python run_helico.py
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run run_helico.py --limit 1
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run python run_helico.py
uv run python analyze.py
uv run python analyze_contacts.py
uv run python audit_official_esm.py
uv run python audit_ground_truth.py --cif-cache /path/to/exp245/cif
uv run python audit_training.py
uv run python analyze_audit.py
uv run python build_summary.py
uv run python publish_to_hf.py --upload
uv run pytest -q test_protocol.py
```

Preparation additionally needs the local exp222 corpus and MMseqs2 (`--corpus`
and `--mmseqs`). Published frozen inputs permit downstream reproduction without
those source checkouts. Large inputs and predictions go to the public HF bucket;
small tables, plots, timings, and source live here. Extract `audit.tar.gz` into
`scratch/` before rerunning the audit: its frozen references remove the need for
the original source worktrees. The ground-truth audit uses frozen CIFs when
present; `--cif-cache` only supplies originals on the initial run. The training
audit requires the feature cache produced by `extract_training.py`.

For a published head downloaded to a different location, pass
`uv run python predict_contacts.py --checkpoint /path/to/step-200`.

The public bundle preserves the experiment's top-level script/data/plot layout.
To reproduce the analysis without rerunning inference, download it into an empty
directory with `hf buckets sync hf://buckets/open-athena/MarinFold/data/exp387-esm-contacts-helico .`,
then run `uv sync`, `uv run python analyze.py`, and
`uv run python build_summary.py`. For prediction reproduction, extract the five
`*.tar.gz` files into `scratch/`; each archive contains its named directory.
Download the head separately using the checkpoint URI in the publication manifest.
Running Helico additionally requires the pinned Helico checkout and Modal
checkpoint volume described in `run_helico.py`.

For Figure 3 alone, `uv run python analyze_contacts.py --render-only` regenerates
all comparisons from committed per-protein scores. To rescore the saved full ESM
matrices, extract `inputs.tar.gz` and `predictions.tar.gz` into `scratch/` and run
without `--render-only`. Baseline inputs are already frozen under `data/`;
`--blog-data /path/to/blog/scripts/marinfold/data` explicitly refreshes them.
Add `--native-head-only` to render the focused Figure 3 with the nine original
baselines and only the native-ConFind-trained ESM head; this also writes its
low-Neff counterpart. All scoring data and benchmark definitions are unchanged.
The audit plot can be regenerated from committed tables alone with
`uv run python analyze_audit.py --render-only`.

For the ESM-C arm, download the pinned backbone into `scratch/esmc_backbone`
with `uv run hf download biohub/ESMC-600M --revision 5e366569e675ad5ae3512f66bf0b53ffe80ee83e --include '*.json' --include 'model.safetensors' --local-dir scratch/esmc_backbone`.
Run `uv run python esmc_pipeline.py extract`, then `train`, then `predict`.
Extraction checks the sampled pairs against the ESM2 feature cache produced by
`extract_training.py`. Published `esmc_predictions.tar.gz` contains all saved
score matrices, timings, Figure 3 ranked pairs, and Helico conditioning maps.
`uv run python analyze_esmc.py` regenerates both ESM-C plots entirely from
committed CSVs. `publish_to_hf.py --archive esmc_predictions --upload` refreshes
this archive, all reports, and both head checkpoints while retaining previously
packaged ESM2 archives; omitting `--archive` rebuilds every archive.

## Conclusion

The released ESM-2 contact head is a useful L/2-contact baseline: Helico achieves
0.489 GDT-TS and 0.636 lDDT on the 305 natural proteins, similar in GDT-TS to
the archived MarinFold-conditioned result. Training a 661-parameter head on
native-ConFind labels is inexpensive, but this fixed recipe gives **no clear
improvement in contact precision or reconstructed structure accuracy**. The
refit improves validation probability loss without improving contact ranking.
Under Figure 3's exact contact metric, both ESM heads achieve about 0.475 precision,
substantially below MarinFold's 0.717 despite similar downstream Helico GDT-TS.
This conclusion concerns the tested linear head and training recipe; it does
not establish a ceiling for larger backbones or richer heads. The ESM-C 600M
extension improves ConFind precision to **0.5066**, a **+0.0320** paired gain over
the ESM2 refit, while remaining below MarinFold's **0.7166**. Its low-Neff score
does not improve. ESM-C-conditioned Helico folding remains untested.
The blog is unchanged.
The independent audit reproduces the model outputs and training exactly;
the released head achieves 78.3% at L/2 on the conventional 8 Å Cβ target.
The low ConFind precision is primarily a target-definition mismatch, with a
negligible contribution from the shared ground-truth alignment errors.
