---
marinfold_experiment:
  issue: 387
  title: 'exp: ESM contact heads through Helico on 305 FoldBench monomers'
  kind: evals
  branch: exp387/esm-contact-helico
---

# exp: ESM contact heads through Helico on 305 FoldBench monomers

[Issue #387](https://github.com/Open-Athena/MarinFold/issues/387).
This experiment adds two ESM contact-head comparisons to a standalone version
of the blog's Figure 5. It does not edit the blog.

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

Contact prediction is complete. Mean ConFind precision at L/2 is **0.474834**
for the released head and **0.474360** for the refitted head. The paired change
is **−0.000474**, 95% interval **[−0.005605, +0.004640]**. For 14 proteins with
Neff<10, the means are 0.261048 and 0.259402.

Helico structure evaluation is in progress. Two arms require 1,830 structures;
the conservative full-run estimate is $41.31.

## Reproduction and artifacts

`uv.lock` pins local dependencies. `data/esm_provenance.json` records the ESM
backbone and released-head hashes. `data/training_manifest.csv` identifies all
training/validation structures and checksums. The selected head includes its
normalization statistics, tokenizer vocabulary/settings, and backbone identity.

```bash
uv sync
uv run python prepare.py --source /path/to/exp325_evals_writeup_analysis \
  --blog-data /path/to/open-athena.github.io/scripts/marinfold/data
uv run python extract_training.py
uv run python train_head.py
uv run python predict_contacts.py
HELICO_DRY_RUN=1 uv run python run_helico.py
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run run_helico.py --limit 1
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run python run_helico.py
uv run python analyze.py
uv run python build_summary.py
uv run python publish_to_hf.py --upload
uv run pytest -q test_protocol.py
```

Preparation additionally needs the local exp222 corpus and MMseqs2 (`--corpus`
and `--mmseqs`). Published frozen inputs permit downstream reproduction without
those source checkouts. Large inputs and predictions go to the public HF bucket;
small tables, plots, timings, and source live here.

## Conclusion

This small ConFind-specific linear refit does not improve mean contact precision.
Structure accuracy remains to be measured.
