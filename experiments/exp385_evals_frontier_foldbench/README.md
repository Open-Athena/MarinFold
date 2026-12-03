---
marinfold_experiment:
  issue: 385
  title: 'exp: tool-free frontier and Coatl-1 models on FoldBench'
  kind: evals
  branch: codex/exp385-frontier-foldbench
---

# exp: tool-free frontier and Coatl-1 models on FoldBench

[Issue #385](https://github.com/Open-Athena/MarinFold/issues/385).

## Question

How accurately can OpenAI and Anthropic reasoning models predict protein contacts
and three-dimensional Cα structures from sequence, with no tools or lookup?
Compare native-packing contacts, conventional Cβ8 contacts and direct structures
on the same FoldBench proteins against MarinFold and MarinFold+Helico references.
The December 3 extension adds the biological language model Coatl-1 to the same
frozen comparison, using its native structure-generation interface and a separate
direct top-L/2 contact-list arm.

## Protocol

The frozen panel is `openai/gpt-6.2-astra` through OpenAI and
`anthropic/claude-fable-5.2` through Anthropic, accessed via OpenRouter. Both use
high reasoning effort and one completion per protein. The pilot uses a 32,768-token
combined reasoning/output ceiling. Round 2 is prepared with a shared 65,536-token
ceiling after observed pilot truncations, and is reported separately. Temperature
and top-p are provider defaults because these
models do not expose identical sampling controls. Equal effort labels and token
ceilings do **not** establish equal internal compute. Model catalog entries,
request hashes, and all target identities are frozen in `data/`.

The authorized caps are **$25 for the pilot and a separate $100 for round 2**.
The December 2 extension shares that same $100 follow-up cap across the resumed
native-contact round and the new Cβ8 and direct-structure pilots; it does not add
another spending allowance.
Eight pilot proteins comprise six natural sequence-length quantiles, including
the shortest and longest, and the two interior design quartiles. Round 2 uses
the remaining allowed targets in a fixed hash order independent of scores.
Both models are dispatched together for each target if budget remains.
Reservations cover maximum completion tokens plus a conservative input bound;
unknown billing and interrupted attempts retain their full reservation. There
are no automatic retries, fallback models, repair calls, or best-of-N selection.
Resume never repeats a request that already has a durable intent record.
The initial explicit recovery option is `--retry-gateway-rejections`: it archives
and repeats only HTTP 402 responses marked `in_flight_budget_exhausted` with
`provider_name: null`, which definitively rejected the request before inference.
Those physical attempts remain in `data/gateway_rejections.csv` and the archive.
Unknown-cost failures, content failures and truncated generations are never
retried by that option. The December 2 expansion adds one separate, explicit
service-recovery amendment: `--retry-empty-responses` may replay a whitespace-only
HTTP 200 once. No model output was delivered, and the original request's **full
unknown-cost reservation is retained**, rather than treated as free. Both physical
requests are preserved in the public archive; `service_failures.csv` records the
original failure. Nonempty malformed responses, truncations and other model
errors are not eligible for this recovery.

The allowed universe is exp245's **97 natural eval-val proteins and 19 eval-denovo
designs**. Eval-test is not submitted or scored. The existing `8uxt_A` exclusion
is preserved. Targets use the published `input_seq` and its coordinates,
including unknown amino acids, unresolved positions, and tags. Only the anonymous
sequence in numbered ten-residue blocks, its length, task instructions, and
output budget reach the model. No PDB identifier, protein/benchmark name,
taxonomy, MSA, resolved-residue mask, structure, reference contacts or baseline
prediction is supplied.

`system_prompt.txt` explicitly forbids browsing, retrieval, databases, external
models, files, code execution, and any other tool use. Requests set `tools: []`,
`tool_choice: none`, and `plugins: []`; no online model variant is used. Routes
are pinned, fallbacks disabled, parameter support required, and returned
model/provider identity validated. Tool calls, retrieval annotations, refusals,
truncation and malformed JSON are rejected and recorded. Individual invalid or
duplicate pairs are counted and removed; strict pair compliance is reported
separately from contact accuracy. These are enforceable
client/API restrictions, not an audit of private serving infrastructure. Python
execution is **not** enabled in this arm.

The [sokrypton prompt](https://gist.github.com/sokrypton/3b420e68ad19e24e4a17225b2e2f3cbe)
inspired the secondary-structure/topology/register approach. It was adapted:
its Cβ-distance definition differs from the benchmark, and plotting/execution
steps would violate this arm. We explain the canonical native-amino-acid
pyconfind definition: degree ≥0.001, contact-distance 3.0 Å, clash-distance 2.0 Å,
dcut 25.0 Å, sequence separation ≥6. The model infers packing without the unknown
backbone and returns up to 2L unique one-based pairs in confidence order, plus a
brief recognition disclosure. Recognition from model weights is allowed and
disclosed; lookup is prohibited. Recognition is self-report, not a memorization
audit.

## Scoring and comparison

`analyze.py` calls **exp89's actual `compute_metrics.py`** against exp245's frozen
ground truth. Pairs convert once to zero-based coordinates. Strictly decreasing
positive rank scores fill a symmetric L×L matrix; unspecified pairs receive zero.
Every model uses the same resolved-residue candidate pairs. Outputs include
precision at L, L/2, L/5 and R for all/short/medium/long ranges, plus diagnostic
AUC. **Cross-predictor AUC is not a comparison metric.** All- and long-range
R-precision lead the report.

Headlines use targets with completed generation attempts from both models,
assigning zero precision to invalid model outputs and truncations. Service errors
exclude that target for both models until recovered; those cases are listed in
`infrastructure_excluded.csv` rather than mistaken for model errors. `status`
permits success-only analysis without hiding scientific failures.
Targets not dispatched because of the cap remain unmeasured. Lists shorter than
2L are accepted and actual counts reported. Exp89's stable sort breaks ties among
unpredicted pairs; `tie_sensitivity.csv` separately reports uniform-random zero-tail
R-precision and positive-score coverage at R.

The matched reference is **MarinFold exp277 step266344**, the same 100-rollout,
resampled contact source as [exp311's Helico evaluation](../exp311_evals_helico_exp277_contact_count_sweep/README.md).
Additional frozen references are exp245's MarinFold generations, sequence-KNN
nulls, Protenix-v2 and ESMFold. No baseline is rerun. Every aggregate uses matched
attempted proteins. Natural and designed targets are separate. Paired differences
and 95% intervals use a fixed-seed 10,000-replicate protein bootstrap. Pilot
intervals on the small, length-stratified cohort are descriptive.

One frontier completion versus 100-rollout MarinFold compares two inference
recipes, not equal compute. The KNN nulls are useful references but neither
matches the frontier models' unknown training corpora. FoldBench is public and
predates these frontier models: **no result here establishes contamination-free
generalization**. A prompt cannot disable memorization.

`strata.csv` reports viral/nonviral and frozen low-MSA-depth cuts. There are no
natural eval-val members in the frozen low-MSA cut: its five natural FoldBench
proteins are in eval-test. Their coverage is explicitly zero, without opening
the held-out split. Eligible low-MSA designs are reported separately.

The original arms measure **contact prediction**. The December 2 extension below
also measures direct model-generated Cα structures. No frontier contacts are fed
through Helico; the structural reference is the existing MarinFold+Helico predictor.

## Reproduction

Run from this directory:

```bash
uv sync --python 3.12
uv run pytest -q
# Only when creating a new protocol; committed data already contains this output:
uv run python prepare.py

# Set OPENROUTER_API_KEY privately, or pass --key-file /path/to/private/env.
uv run python run.py --stage pilot --concurrency 4
uv run python analyze.py
# Freeze only after the pilot has finished; existing files must not be overwritten.
uv run python prepare_round2.py --max-tokens 65536
uv run python run.py --stage round2 --concurrency 4
uv run python analyze.py
uv run python build_summary.py
uv run python publish_to_hf.py --upload
```

The runner locks its artifact directory. `--limit-targets 1` is the initial paired
smoke gate; a subsequent run without it completes the stage without resubmitting
that target. An intent without a result is an interrupted/unknown-cost attempt
requiring inspection, not an automatic retry.

### Pilot implementation amendments

Before reading ground-truth scores, the first GPT response exposed short-separation
pairs in an otherwise usable ranked list. Another response exceeded the requested
2L output size. Parser version 3 retains valid pairs from the first 2L entries
in their original ranking and audits noninteger, out-of-bounds, short-separation
and duplicate pairs, and records the ignored excess entries. `reparse.py` applies this deterministic change to the same
saved response, preserving its initial parser status; it does not call a model.
This amendment changes output handling, not prompts or predictions. The first
Claude response used all 32,768 completion tokens for reasoning and produced no
final content; it remains a truncation failure.
The larger round-2 allowance changes no model, prompt, reasoning effort or target
selection. Its 108 targets are disjoint from the eight pilot proteins. The two
rounds are not pooled in headline statistics when their ceilings differ.

A 14-request pilot fan-out also hit OpenRouter's account-level in-flight credit
limit. Confirmed pre-inference rejections are recovered at lower concurrency.
This is tracked separately from paid model failures; actual funds can be lower
than an API key's configured spending limit.

`data/timings.csv` records per-input wall time. API round-trip includes network
and provider queueing. Pure inference time, model loading and GPU metadata are
unobservable and remain missing. API latency cannot be equated to AF3-style
pure inference time. No W&B run is created.

Small numeric results, prompt/configuration, manifests and plots are committed.
Raw requests/responses and score matrices live in ignored `artifacts/` and the
public HF archive identified by `data/publication_manifest.json`. Credentials
are loaded outside this tree and never saved in requests or archives.
Configuration follows the [OpenRouter parameters](https://openrouter.ai/docs/api_reference/parameters),
[reasoning-token documentation](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)
and [OpenAI reasoning documentation](https://developers.openai.com/api/docs/guides/reasoning).

## December 2 extension: conventional contacts and direct structures

Following the user's request and account top-up, two additional pilots use the
**same original eight proteins**, including earlier failures. Both models retain
high reasoning effort, a 65,536-token ceiling, one response per target, anonymous
sequence input, and the strict prohibition on tools, lookup and execution.
All prompts and per-request hashes are frozen separately in `cb8_protocol.json`
and `structure_protocol.json`. These are exploratory development pilots, not
evidence that all possible prompts or reasoning budgets have been optimized.

**Cβ8 contacts.** The definition follows the gist: Cβ distance ≤8 Å, Cα for
glycine, and sequence separation ≥6. The prompt retains its sequence-pattern,
topology and register reasoning guidance while requiring the same ranked JSON
pair list as before. We report conventional precision at L, L/2 and L/5, plus
all- and long-range R-precision. The original native-contact predictions and the
frozen MarinFold exp277 score matrices are also scored against this geometric
truth on exactly the same candidate pairs. MarinFold was trained for native
packing contacts; this is a transfer comparison, not a Cβ-trained checkpoint.
The new Cβ8 predictions are additionally scored against native truth as a
diagnostic. Comparing new and original prompts changes both definition and
token ceiling (65,536 versus 32,768), so their difference is not a causal estimate
of the contact-definition effect alone.

`prepare_geometry.py` verifies exp311's published structure and score-matrix
checksums. It requires an exact full entity-sequence match before using
`label_seq_id - 1` as the prompt index. Cβ scoring uses actual observed atoms,
highest-occupancy alternate conformations, and no virtual Cβ reconstruction;
zero-occupancy/missing atoms are excluded. Glycine alone substitutes Cα.
`geometry_coverage.csv` records each target's denominator. No held-out targets
are downloaded or scored by this extension.

**Direct 3D structures.** Models return a Cartesian Cα trace, one row per sequence
position, in angstroms. This avoids unnecessary all-atom output overhead while
supporting the exact Cα GDT-TS and TM-score used by exp311. Coordinates are never
optimized, regularized, inferred from contacts, or repaired. Adjacent-Cα spacing,
nonadjacent collisions, completeness, and Cα-only PDB exports are saved.

The first GPT response on `8ak2_A` contained 296 rows for 297 residues. Parser
amendment `ca-v2` retains shorter arrays as fixed prefixes (row i is residue i),
audits missing tail/excess rows, and preserves the original strict-parser result.
It uses no reference information or model repair calls. Missing resolved residues
receive zero GDT/lDDT contribution; TM-score normalizes to the full resolved
reference length. No coordinate is shifted to match the answer. Original and
amended status are both retained; exact-length compliance is reported separately.

`score_structure.py` uses Helico revision
`b10385d736673c81b10e70d1099962af6f2573c0`, the exact exp311 source. Its GDT-TS is
the fraction within 1/2/4/8 Å after one global Kabsch fit, not an iterative
maximum-subset implementation. TM-score uses TM-align structural alignment,
normalized to the reference length. Reference atoms follow the exact Helico
parser and atom-matching code, including its alternate-conformation and occupancy
policy. Tokenization maps modified residues to their canonical parents, and the
full matched-atom count is checked against exp311 for every target. No included ligand contributes
an atom named CA or C3' to the legacy metric selector. `8oys_A` has 190 parsed
residues but only 188 Cα atoms; both predictors use those same 188 Cα atoms.

References are **MarinFold+Helico top-L**, selected among three diffusion samples
by confidence, and **MarinFold+Helico confidence sweep**, selected across contact
counts and samples using Helico confidence. Neither selection uses ground truth.
These retain their original inference recipes rather than matching frontier
compute. The frozen Helico run also takes its protein sequence from the parsed
reference chain, whereas frontier models receive the full published sequence,
including unresolved positions. Scoring matches the same observed Cα atoms,
but this input-construction difference means the structure comparison is not
a fully controlled same-input ablation. Cα-only lDDT is diagnostic: it is not compared to the stored all-atom
Helico lDDT. The legacy coordinate-component RMSD is multiplied by √3 for both
sides to report conventional Cα RMSD. Invalid model outputs count as zero on
bounded accuracy metrics; service errors are excluded for both models.

To reproduce the extension after the frozen manifests already exist:

```bash
uv run python prepare_geometry.py
uv run python run_variants.py --key-file /path/to/private/env --concurrency-per-arm 8
uv run python reparse_structures.py
uv run --project /path/to/pinned/helico --no-sync python score_structure.py
uv run python analyze_variants.py
uv run python plot_structure_traces.py
# The expansion protocol is already frozen; do not recreate it on resume.
uv run python prepare_geometry.py --stage cb8_round2
uv run python run.py --stage cb8_round2 --key-file /path/to/private/env --concurrency 8
uv run python summarize_budget.py
uv run python analyze_variants.py
uv run python build_summary.py
uv run python publish_to_hf.py --upload
```

`run_variants.py` permits concurrent arms only when their entire remaining
worst-case reservation plus all previous follow-up spending fits under $100.
Otherwise, each arm can run sequentially through `run.py --stage cb8` or
`--stage structure`, with the same shared accounting and process lock.

## Results

### Conventional-contact pilot

All **16/16 Cβ8 requests are usable**, for **$10.204078**. On the same six natural
proteins, conventional contact precision at L is 0.2162 for GPT and 0.3418 for
Claude, versus 0.5124 for MarinFold's native-contact scores. This setting is
more favorable to the frontier models than the original native-packing task.

| Cβ8 pilot cohort | Metric | GPT-6.2 Astra | Claude Fable 5.2 | MarinFold exp277 |
|---|---|---:|---:|---:|
| Natural eval-val, n=6 | Precision at L | 0.2162 | 0.3418 | 0.5124 |
| Natural eval-val, n=6 | R-precision | 0.1611 | 0.2150 | 0.3488 |
| Designs, n=2 | Precision at L | 0.4169 | 0.3922 | 0.5781 |
| Designs, n=2 | R-precision | 0.3024 | 0.2607 | 0.4396 |

When the original 32k native-prompt outputs are scored against the **same Cβ8
truth**, natural precision at L is 0.1793 for GPT and 0.1931 for Claude. New-prompt
improvements are therefore +0.0368 and +0.1487 respectively, with the ceiling
change and two earlier Claude failures included. Full paired intervals, long-range
results, output audits and tie sensitivity are in the accompanying CSVs.

![Conventional-contact precision](plots/cb8_precision_at_l.png)

### Direct-coordinate pilot

The direct-structure arm costs **$14.181532**. GPT returns eight usable traces,
including fixed prefixes of 296/297 and 741/761 residues. Claude returns six
complete traces; `8ak2_A` and `7znz_A` consume all 65,536 tokens in reasoning and
return no coordinates. Those failures count as zero. The shorter GPT `8ak2_A`
trace still covers every reference Cα; the `7znz_A` trace covers 741/761.

| Direct-structure cohort | Metric | GPT-6.2 Astra | Claude Fable 5.2 | MarinFold+Helico top-L | MarinFold+Helico confidence sweep |
|---|---|---:|---:|---:|---:|
| Natural eval-val, n=6 | TM-score | 0.3269 | 0.2227 | 0.6579 | 0.6973 |
| Natural eval-val, n=6 | GDT-TS | 0.0587 | 0.0471 | 0.4343 | 0.4232 |
| Designs, n=2 | TM-score | 0.4743 | 0.5702 | 0.7864 | 0.9525 |
| Designs, n=2 | GDT-TS | 0.2271 | 0.2604 | 0.6531 | 0.9138 |

The strongest individual frontier result is the designed protein `8oys_A`:
Claude TM-score 0.7388 and GPT 0.6528, versus 0.9410 for the confidence-selected
MarinFold+Helico structure. This is a post-hoc example, not an aggregate claim.
Most traces have plausible local Cα spacing, but global topology is substantially
less accurate than the Helico reference. Geometry audits retain nonlocal clashes.

![Direct structure TM-score](plots/structure_tm_score.png)
![Every pilot structure overlaid on its reference](plots/structure_traces.png)

### Larger Cβ8 round

The Cβ8 setting was selected for the remaining shared follow-up budget after the
pilots. This round is disjoint from the original eight proteins and uses their
exact Cβ8 prompt, models, reasoning effort and token ceiling. The previously
frozen hash order is preserved. Its universe contains 107 targets: `7pv5_A` has
no verified exp311 reference bundle and is explicitly excluded before inference.
All remaining reference sequences and coordinate indices passed validation.
The pilot and expansion are reported separately to avoid treating the
length-stratified pilot as a representative benchmark sample.

The expansion stopped at the shared budget limit after **47 paired targets:
40 natural proteins and seven designs**. It produced 94 billed responses for
**$57.581604**. GPT returns usable contacts on 47/47 targets; Claude on 44/47.
Claude exhausts the 65,536-token ceiling on `7x8l_A`, `8eo5_A` and `7wzm_A`;
these failures count as zero. Two whitespace-only service responses were each
replayed once, retaining **$5.307176** in unknown-cost reservations. Both recoveries
succeeded, so no served target is excluded from the final paired comparison.
The remaining 60 eligible expansion targets are unmeasured.

| Expanded Cβ8 cohort | Metric | GPT-6.2 Astra | Claude Fable 5.2 | MarinFold exp277 |
|---|---|---:|---:|---:|
| Natural eval-val, n=40 | Precision at L | 0.1531 | 0.2650 | 0.5577 |
| Natural eval-val, n=40 | R-precision | 0.1181 | 0.1769 | 0.3977 |
| Designs, n=7 | Precision at L | 0.3722 | 0.3587 | 0.7150 |
| Designs, n=7 | R-precision | 0.3040 | 0.2671 | 0.5597 |

Natural-protein precision-at-L differences relative to MarinFold are −0.4046
for GPT (95% paired bootstrap interval [−0.4619, −0.3411]) and −0.2927 for Claude
([−0.3499, −0.2348]). Natural long-range R-precision is 0.0697, 0.1464 and 0.3857,
respectively. Uniform zero-tail tie breaking changes individual all/long-range
R-precision scores by at most 0.0344; the full sensitivity table is retained.
The larger sample preserves the pilot's natural-protein ordering, while the
design cohort remains small and is reported separately.

![Expanded conventional-contact precision](plots/cb8_round2_precision_at_l.png)

### Original native-contact pilot

The pilot completed **16 paid generations on eight targets for $7.798878**:
$2.139982 for GPT-6.2 Astra and $5.658896 for Claude Fable 5.2. Seven additional
requests were rejected by OpenRouter before inference and recovered without a
generation charge. All expected pilot targets are accounted for.

| Pilot set | n | GPT-6.2 Astra | Claude Fable 5.2 | MarinFold exp277 |
|---|---:|---:|---:|---:|
| Natural eval-val | 6 | 0.0897 | 0.0754 | 0.4543 |
| Eval-denovo designs | 2 | 0.1828 | 0.1311 | 0.6083 |

Values are canonical all-range contact R-precision. Natural-protein 95% bootstrap
intervals are [0.0449, 0.1575] for GPT, [0.0240, 0.1337] for Claude, and
[0.2858, 0.6117] for MarinFold. These intervals describe a tiny, length-stratified
pilot, not a representative full-benchmark estimate.
On the same six natural proteins, **long-range R-precision** is 0.0373 for GPT,
0.0481 for Claude, and 0.4342 for MarinFold. The complete per-protein and paired
bootstrap tables are committed under `data/`.

GPT produced usable outputs on 8/8 targets; Claude on 6/8. Claude exhausted the
32,768-token allowance on `8ak2_A` and `8akh_A`, using it entirely for reasoning
and returning no final prediction. Those failures count as zero. Pair audits
record short-separation contacts and, for GPT, duplicated and excess contacts;
all removals and original responses are retained. Conditional-on-success scores
alone would hide these failures and change the target population.
Only 1/8 GPT outputs satisfies the pair contract without removal, versus 4/8
Claude outputs (another two Claude outputs are usable after pair filtering, and
two truncate). The largest individual difference from uniform zero-tail tie
breaking is 0.0050 R-precision, recorded separately from the canonical scores.

![Pilot contact accuracy](plots/pilot_contact_comparison.png)

The native-contact second round uses the frozen 65,536-token ceiling. It first
paused after five targets for account funding, then resumed after the top-up to
**eight targets / sixteen paid generations**, costing **$8.091550**. All sixteen
predictions are usable. The remaining budget was directed to the new user-requested
protocols, leaving 100 native-round targets unmeasured. One pre-inference gateway
rejection from December 1 was recovered and remains separately recorded.

| Native round-2 completed subset | n | GPT-6.2 Astra | Claude Fable 5.2 | MarinFold exp277 |
|---|---:|---:|---:|---:|
| Natural eval-val | 6 | 0.1011 | 0.1217 | 0.3851 |
| Eval-denovo designs | 2 | 0.1563 | 0.1510 | 0.6016 |

These are all-range R-precision values. Natural long-range R-precision is 0.0797,
0.1159 and 0.3721 respectively. The eight targets are the first entries of the
frozen hash order; they were not selected using observed scores. This incomplete
round is too small for a population claim and is not pooled with the pilot.
Its successful 514-residue Claude generation took 543.6 seconds and cost $2.2072.

![Partial second-round contact accuracy](plots/round2_contact_comparison.png)

The two native-contact rounds cost **$15.890428** across 32 paid generations on
16 distinct proteins. The Cβ8 and direct-structure pilots add **$24.385610** for
32 more generations, before the larger Cβ8 expansion. Eight December 1 gateway
rejections incurred no generation charge.

### Final accounting and validation

| Stage | Known charges | Unknown-cost reservation | Budget pool |
|---|---:|---:|---|
| Original native pilot | $7.798878 | $0 | Separate $25 pilot cap |
| Native follow-up | $8.091550 | $0 | Shared $100 follow-up cap |
| Cβ8 pilot | $10.204078 | $0 | Shared $100 follow-up cap |
| Direct-structure pilot | $14.181532 | $0 | Shared $100 follow-up cap |
| Cβ8 expansion | $57.581604 | $5.307176 | Shared $100 follow-up cap |
| **All follow-up work** | **$90.058764** | **$5.307176** | **$95.365940 upper bound** |

Known charges across both budget pools total **$97.857642**. Unknown billing is
not treated as free or included in that known-charge total. No requests remain
outstanding. The next frozen model pair would require a $5.304560 reservation,
exceeding the $4.634060 uncommitted follow-up allowance, so dispatch stopped
without changing the token ceiling or skipping ahead to cheaper proteins.
`data/budget_summary.json` preserves the per-stage accounting.

The final audit verifies all 158 canonical requests against frozen hashes and
regenerated sequence-only payloads, confirms the returned model/provider identities,
checks tool/plugin/fallback restrictions and timing coverage, and verifies that
the 47 expansion targets are exactly the permitted hash-order prefix. There are
168 physical requests including the two unknown-cost service failures and eight
free gateway rejections. No eval-test target is submitted or scored. All 53 local
tests pass; Ruff and the targeted Pyrefly checks pass. The structural scorer also
passes rigid-transform, partial-prefix and unresolved-tail checks.
`data/integrity_audit.json` records the final request and accounting checks.

Raw requests, responses, parsed predictions, scores and numeric tables are
published in the [public artifact archive](https://huggingface.co/buckets/open-athena/MarinFold/tree/data/frontier-foldbench-exp385/v1).
`data/publication_manifest.json` records its exact file list and SHA-256.
The publisher verifies an anonymous download against that checksum.

## Coatl-1 extension (December 3)

[Coatl-1](https://huggingface.co/Recension/Coatl-1) is a 2.89B-parameter
biological language model, rather than a general-purpose frontier model.
This comparison pins weights, tokenizer and Recension's inference engine to
revision `f479fd5eee0bde941bcf6ba5b76d3cc308556dd4`. All file hashes,
55 target identities and request hashes were frozen before inference in
`data/coatl_protocol.json`. The targets are exactly the existing eight-protein
pilot plus the 47-protein contact expansion; no eval-test proteins are added.
Inference runs locally in bfloat16 on one RTX A5000 and adds no OpenRouter charge.

The [released engine](https://huggingface.co/Recension/Coatl-1/blob/f479fd5eee0bde941bcf6ba5b76d3cc308556dd4/engine/README.md)
supports native internal-coordinate generation with a sequence-dependent grammar.
We use that interface: final-channel chat with reasoning disabled, temperature
0.6, top-k 50, top-p 1, seed 42, one sample per target, and a ceiling of 40L+32
tokens. These are the engine's default sampling settings, with a length-based
ceiling sufficient for its structure grammar. The prompt supplies the anonymous
full sequence and explicitly forbids tools, lookup and code execution. The local
engine has no tool executor and reads no reference structures. Its grammar
enforces residue identities, field counts, 10-degree angle bins and terminal
missing values; it does not choose the angle predictions. No quality retries,
reference-based selection, relaxation or learned external folding model are used.

One input, design `5sbj_A`, contains `X` at both ends. The released constraint
rejects this sequence. A documented input-support amendment, frozen before
generation on that target, uses unconstrained final-channel chat with the same
sequence, prompt and sampling. No amino acid is substituted or removed.
`data/coatl_protocol_amendment.json` records this exception. Its output is scored
under the same complete-sequence contract, and a malformed or truncated answer
receives zero bounded accuracy. It is not silently removed from any comparison.

The native output is decoded as phi, psi, omega, Cprev-N-CA, N-CA-C and
CA-C-Nnext angles, followed by residue-specific chi angles. Backbone bond lengths
are fixed at N-CA 1.458 Å, CA-C 1.525 Å and C-N 1.329 Å. Independent Biopython
measurements verify torsion signs, bond angles, residue indexing and chirality.
Raw chi predictions are retained, but this experiment scores the reconstructed
backbone rather than claiming an all-atom reconstruction. These results evaluate
this documented decoder of the native format; they are not a reproduction of
Recension's separate folding benchmark pipeline. Structure metrics use
the **same pinned Helico scorer and exact reference atom mapping** as the
frontier pilot. The original GPT/Claude score CSV is byte-for-byte unchanged
after factoring out the shared reference mapping.

A scorer-only round-trip check demonstrates an important representation limit.
For the fully resolved 38- and 761-residue pilot backbones, reconstruction from
**unrounded reference angles** with these fixed bond lengths gives TM-scores
0.9996 and 0.9995. Rounding those same angles to the native grammar's 10-degree
bins lowers TM-score to 0.6497 and 0.3380, respectively; the long target's Cα RMSD
is then 24.0 Å. These are reference-derived diagnostics, **not predictions or
mathematical upper bounds**. They show that accumulation of discretization error
is material, especially for longer chains. No reference angles enter inference,
and no model output is corrected using them. The CSV and generating script are
`data/coatl_reference_roundtrip.csv` and `check_coatl_roundtrip.py`. Direct contact
prediction avoids this particular coordinate-decoding problem.

For contacts, a predicted pseudo-Cβ is reconstructed from N/CA/C using the
[ProteinMPNN expression](https://github.com/dauparas/ProteinMPNN/blob/main/protein_mpnn_utils.py#L881-L884),
with Cα for glycine. Pairs are ranked by inverse predicted distance. Ground truth
remains **actual observed Cβ within 8 Å**, with Cα for glycine and separation ≥6;
no virtual atoms are introduced into the reference. Thus the same contact metric
is applied to a different output pipeline: structure-derived distances for Coatl,
explicit ranked pairs for GPT/Claude, and frozen native-contact scores for MarinFold.
The requested **top-floor(L/2) precision** comparison is reported for this native
output pipeline on both Cβ8 and native-packing truth. The latter retains the same
predicted distance ranking; it does not reconstruct pyconfind packing degrees.
This provides a contact comparison that does not depend on Coatl following a
contact-list JSON instruction. Long-range results (separation ≥24), precision at
L and L/5, and R-precision are retained in the per-protein and summary CSVs.
The structure-constrained output format and inference compute are not matched
to the frontier models' Cartesian JSON format and reasoning budgets.

Recension's published [**FoldingBench**](https://recension.ai/posts/foldingbench/)
is a different, 30-protein benchmark using
50–100-residue targets and a composite score. Its reported score and training-set
homology exclusion do not establish performance or decontamination on our
**FoldBench** cohort. Coatl's exposure to these particular FoldBench structures
is unverified. The `coatl_contact_by_length.csv` and `coatl_structure_by_length.csv`
tables add a descriptive length breakdown, including 50–100 residues. These are
post-hoc strata of the fixed cohort, not a reproduction of Recension's benchmark
or a newly selected headline cohort. The previously documented full-sequence versus parsed
reference-chain input difference for Helico also remains.

The full reference audit identifies nine expansion proteins whose frozen Helico
Cα selector also includes nonprotein atoms named `CA` (for example, an atom of
the FLC ligand in `8bgb_A`). `data/coatl_structure_reference_exclusions.csv`
lists them. Those targets are excluded for **both** predictors from the auxiliary
expanded 3D comparison, leaving 31 natural proteins and seven designs; the
original eight-protein structure pilot is unchanged. All 55 proteins remain in
the contact comparisons. This is a reference-compatibility exclusion, independent
of Coatl's predictions or accuracy, rather than a model-output failure.

Reproduction uses `prepare_coatl.py` to download and verify the pinned files;
`run_coatl.py` runs with the `coatl` dependency extra and the downloaded
`engine/src` on `PYTHONPATH`, with `HF_HUB_OFFLINE=1`. `score_coatl_structure.py`
runs in the pinned Helico environment, and `analyze_coatl.py` joins the frozen
comparisons and builds the plots. Per-protein inference wall time, shared model
and engine setup time, concurrency, token counts and worker metadata are in
`data/coatl_timings.csv`. `total_seconds` includes shared model setup plus the
input's inference and output handling; `request_total_seconds` excludes shared
setup. Shared load time is not paid again for every input and should not be
summed across rows. Inference wall time includes contention with concurrent inputs.
The first two direct-contact smoke requests (`7t9r_A`, both definitions) also ran
concurrently with part of the native-structure run on the same GPU; the remaining
direct requests started after the structure worker exited. These are observed
wall times, not isolated GPU throughput measurements.
Raw requests, token IDs, native angle text and decoded coordinates are included
in the public archive built by `publish_to_hf.py`.

### Native-output contact and structure results

All **55 native structure requests are complete**: 54 satisfy the full-sequence
contract. The unconstrained `5sbj_A` output truncates and counts as zero; there
are no unresolved infrastructure failures. These are protein means, with the
original pilot and disjoint expansion kept separate.

| Cohort | n | Cβ8 P@L/2: Coatl | Cβ8 P@L/2: MarinFold | Native P@L/2: Coatl | Native P@L/2: MarinFold |
|---|---:|---:|---:|---:|---:|
| Natural pilot | 6 | 0.1892 | 0.6493 | 0.0902 | 0.5916 |
| Design pilot | 2 | 0.1463 | 0.7163 | 0.0368 | 0.6949 |
| Natural expansion | 40 | 0.1150 | 0.6911 | 0.0506 | 0.6910 |
| Design expansion | 7 | 0.1987 | 0.8528 | 0.1113 | 0.8513 |

These top-L/2 scores use separation ≥6 and identical resolved candidate pairs.
On the natural expansion, the paired Coatl-minus-MarinFold Cβ8 difference is
−0.5761 (95% protein bootstrap interval [−0.6357, −0.5104]). Restricting to
**long-range pairs, separation ≥24**, gives Cβ8 P@L/2 of 0.0497 versus 0.6102.
The four natural expansion proteins of length 50–100 give 0.1376 versus 0.5518;
that small post-hoc stratum does not reverse the observed ordering. The single
70-residue design in that length band gives 0.7143 versus 0.9429.

![Top-L/2 conventional contacts from native Coatl structures](plots/coatl_top_contacts_cb8.png)
![Top-L/2 contacts scored against native packing truth](plots/coatl_top_contacts_native.png)
![Coatl added to the original precision-at-L comparison](plots/coatl_contacts.png)

| Structure cohort | n | Coatl TM-score | MarinFold+Helico confidence sweep TM-score |
|---|---:|---:|---:|
| Natural pilot | 6 | 0.2401 | 0.6973 |
| Design pilot | 2 | 0.2590 | 0.9525 |
| Natural expansion, compatible references | 31 | 0.2412 | 0.7421 |
| Design expansion | 7 | 0.2695 | 0.9074 |

As an input-support sensitivity check, excluding the single `X`-containing design
from **both** models leaves six expansion designs: Cβ8 P@L/2 is 0.2319 versus
0.8283, and TM-score is 0.3144 versus 0.9434. Natural-protein results are unchanged.
The `coatl_contact_supported_inputs.csv` and `coatl_structure_supported_inputs.csv`
tables preserve this separately from the primary all-input comparison.

The original eight-protein pilot remains the directly matched comparison with
GPT/Claude structures; no frontier 3D expansion was run. All nine incompatible
expansion references are excluded symmetrically as described above. Full metrics,
paired intervals and per-protein observations are retained in the Coatl CSVs.

![Coatl and the frozen structure baselines](plots/coatl_structures.png)
![Every original-pilot Coatl structure overlaid on its reference](plots/coatl_structure_traces.png)

### Auxiliary direct top-L/2 contact-list prompting

The additional user-requested arm asks Coatl for a ranked list of **floor(L/2)
contact pairs directly from sequence**. No coordinates, generated structures or
other model outputs are supplied. Both contact definitions are tested with
separate prompts: conventional Cβ8 and the canonical native-packing definition.
The 110 requests cover the same 55 proteins and are frozen in
`data/coatl_direct_protocol.json` before direct-contact generation. `X` residues
are preserved; no structure grammar is used in this arm.

This tests transfer of the frontier contact-list instruction, including its
numbered sequence blocks, to Coatl. It is an auxiliary instruction-following
experiment, not the model's native structure interface. Its reasoning budget and
prompt have not been optimized for Coatl. For a comparison using Coatl's released
folding interface, use the native-output contact table above; do not interpret
contact-list formatting failures alone as a measure of folding ability.

Coatl uses its native analysis channel with Recension's reasoning-cap mechanism:
up to 4,096 reasoning tokens, followed by a separately budgeted final answer of
at most 16L+1,024 tokens. Sampling remains temperature 0.6, top-k 50, top-p 1,
seed 42, one sample per target/definition. The released cap forces a transition
to the final channel if reasoning reaches its limit. All reasoning and final
token IDs are retained. There is no tool executor, contact grammar, format-repair
call or retry based on output quality. Optional Markdown fences around the JSON
are accepted; within the first L/2 entries, invalid or duplicate pairs are audited
and removed without refilling from excess output.

A separately labeled **post-hoc permissive-extraction sensitivity** was defined
after 74 direct requests had finished. It scans only final-channel text for
complete square-bracket integer pairs, even in malformed or truncated JSON. It
keeps the first floor(L/2) matches before validation, applies the same index and
separation rules, removes duplicates without refilling, and gives no credit for
empty or unresolved slots. It does not inspect reasoning, repair unfinished
pairs, invoke the model again or use reference information in extraction.
Because it does not interpret surrounding prose, an illustrative pair can be
included; this is deliberately a permissive sensitivity, not the strict answer
contract. `data/coatl_permissive_extraction_protocol.json` records its definition,
timing and extractor hash. The primary frozen scoring remains unchanged.

Primary comparisons are **precision at L/2 on sequence separation ≥6**, using
the same resolved residue pairs and exp89 metric implementation for Coatl and
the frozen MarinFold exp277 step266344 score matrices. Contact definitions are
never mixed. MarinFold retains its original 100-rollout/resample inference recipe;
Coatl uses one reasoning completion, so this is not a matched-compute comparison.
Malformed/truncated outputs count as zero. Because the canonical stable tie
break can give incidental credit when Coatl returns too few resolved pairs,
the report also gives a second precision value where every unfilled slot counts
as wrong, along with requested, valid, resolved and correct-pair counts.
`run_coatl_contacts.py` produces the predictions and per-input timings;
`analyze_coatl_contacts.py` writes the paired observations, bootstrap intervals
and plot. `audit_coatl.py` checks all structure and direct-contact requests,
tokens, predictions and timings against their frozen manifests. It also reparses
all 137 usable frontier contact responses and verifies that the shared-parser
refactor leaves their ranked lists, disclosures and pair audits unchanged.

### Direct-contact results

All **110 direct-contact requests are complete**. **15/110** yield usable
lists; **0/110** contain the full requested number of valid distinct pairs.
There are 15 token-limit failures, and 80 other malformed or
invalid outputs. The 4,096-token reasoning cap is reached on 107/110 requests.
No failed output is retried based on quality or omitted from the denominators.

The table reports **P@L/2 with all unfilled or unresolved slots counted as wrong**.
The permissive column is the documented post-hoc final-text extraction sensitivity.
Canonical stable-tie scores, all observations, coverage and paired intervals remain
in `data/coatl_direct_*.csv`; the figure shows both strict scoring variants.

| Cohort | Truth | Usable / attempted | Coatl strict | Coatl permissive | MarinFold |
|---|---|---:|---:|---:|---:|
| Natural pilot | Cβ8 | 1/6 | 0.0009 | 0.0205 | 0.6493 |
| Natural pilot | Native packing | 1/6 | 0.0000 | 0.0000 | 0.5916 |
| Design pilot | Cβ8 | 0/2 | 0.0000 | 0.0081 | 0.7163 |
| Design pilot | Native packing | 1/2 | 0.0000 | 0.0000 | 0.6949 |
| Natural expansion | Cβ8 | 4/40 | 0.0013 | 0.0025 | 0.6911 |
| Natural expansion | Native packing | 6/40 | 0.0000 | 0.0008 | 0.6910 |
| Design expansion | Cβ8 | 1/7 | 0.0000 | 0.0033 | 0.8528 |
| Design expansion | Native packing | 1/7 | 0.0041 | 0.0057 | 0.8513 |

![Direct contact lists, strict and permissive scoring](plots/coatl_direct_contacts.png)

The contact-list prompt transfers poorly under this bounded reasoning protocol.
Permissive extraction recovers some pair mentions but does not close the observed
gap. This does not establish the best possible Coatl contact prompt or reasoning
budget. The native-output contact comparison above is the main folding-interface
comparison, and its decoder limitations remain relevant.

The final `data/coatl_integrity_audit.json` verifies all 165 Coatl requests,
their frozen hashes and allowed targets, model/tokenizer/engine hashes, raw
token/text agreement, predictions, failure classifications and per-input timing
coverage. It also confirms that all 137 usable frontier contact predictions
are unchanged after the shared-parser refactor. All 53 tests, Ruff and targeted
Pyrefly checks pass. Raw records for all three Coatl arms are in the public archive.

## Conclusion

The conventional Cβ8 task is a more favorable setting for the frontier models,
especially Claude, while MarinFold leads the matched pilot and larger contact
comparison. Coatl's native structure interface also trails MarinFold on top-L/2
contacts and MarinFold+Helico on 3D accuracy in these cohorts. The auxiliary
contact-list prompt performs substantially worse than Coatl's native-output
contact pipeline, including under permissive extraction; it is not an optimized
Coatl prompting result.

The Coatl extension and budget-limited frontier rounds are complete. Coatl adds no OpenRouter charges;
post-pilot API work remains below the shared $100 cap with unknown-cost reservations
retained. Results are conditional on the documented prompts, sampling and decoder.
The angle-quantization diagnostic, unsupported input, reference-compatibility
exclusions and different inference recipes are explicit. No result establishes
contamination-free generalization, a faithful reproduction of Recension's separate
FoldingBench pipeline, or equal-compute superiority.
