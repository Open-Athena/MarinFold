---
marinfold_experiment:
  issue: 385
  title: 'exp: tool-free frontier reasoning on FoldBench contacts'
  kind: evals
  branch: codex/exp385-frontier-foldbench
---

# exp: tool-free frontier reasoning on FoldBench contacts

[Issue #385](https://github.com/Open-Athena/MarinFold/issues/385).

## Question

How accurately can OpenAI and Anthropic reasoning models predict protein contacts
from sequence, with no tools or lookup? Compare on the same FoldBench proteins
and contact definition as MarinFold, including the exp277 checkpoint whose
contacts feed Helico.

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
The sole explicit recovery option is `--retry-gateway-rejections`: it archives
and repeats only HTTP 402 responses marked `in_flight_budget_exhausted` with
`provider_name: null`, which definitively rejected the request before inference.
Those physical attempts remain in `data/gateway_rejections.csv` and the archive.
Unknown-cost failures, content failures and truncated generations are never
retried by that option.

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

## Results

### December 2 extension: conventional contacts and direct structures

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
parser, including its alternate-conformation and occupancy policy. All eight
protein chains contain only standard residues; no included ligand contributes
an atom named CA or C3' to the legacy metric selector. `8oys_A` has 190 parsed
residues but only 188 Cα atoms; both predictors use those same 188 Cα atoms.

References are **MarinFold+Helico top-L**, selected among three diffusion samples
by confidence, and **MarinFold+Helico confidence sweep**, selected across contact
counts and samples using Helico confidence. Neither selection uses ground truth.
These retain their original inference recipes rather than matching frontier
compute. Cα-only lDDT is diagnostic: it is not compared to the stored all-atom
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
```

`run_variants.py` permits concurrent arms only when their entire remaining
worst-case reservation plus all previous follow-up spending fits under $100.
Otherwise, each arm can run sequentially through `run.py --stage cb8` or
`--stage structure`, with the same shared accounting and process lock.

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

Round 2 uses the frozen 65,536-token ceiling on the remaining 108 targets, with
a separate $100 cap and a funding check before each new paired batch. It paused
for insufficient account funding after **five targets / ten paid generations**,
costing **$4.255328**. There are **103 unmeasured round-2 targets**. This is a
funding pause, not exhaustion of the authorized $100 experimental cap. One
additional gateway rejection was recovered before inference; all five targets
have usable predictions from both models, with no truncations in this round.

| Round-2 subset completed so far | n | GPT-6.2 Astra | Claude Fable 5.2 | MarinFold exp277 |
|---|---:|---:|---:|---:|
| Natural eval-val | 3 | 0.0760 | 0.0956 | 0.4960 |
| Eval-denovo designs | 2 | 0.1563 | 0.1510 | 0.6016 |

These are all-range R-precision values. Natural long-range R-precision is 0.0525,
0.1018 and 0.4956 respectively. The five targets are the first entries of the
frozen hash order; they were not selected using observed scores. This incomplete
round is too small for a population claim and is not pooled with the pilot.
Its successful 514-residue Claude generation took 543.6 seconds and cost $2.2072.

![Partial second-round contact accuracy](plots/round2_contact_comparison.png)

Across both rounds, **26 paid generations on 13 distinct proteins cost $12.054206**.
Eight gateway rejections in total incurred no generation charge. The runner has
no outstanding requests. Once funded, rerun `run.py --stage round2`; completed
attempts are skipped and the existing $100 cap includes the $4.255328 already
spent. The account-credit check reserves outstanding requests as well as the
next group; gateway limits and other account activity can still cause a
pre-inference rejection, which is separately auditable and recoverable.

Raw requests, responses, parsed predictions, scores and numeric tables are
published in the [public artifact archive](https://huggingface.co/buckets/open-athena/MarinFold/tree/data/frontier-foldbench-exp385/v1).
`data/publication_manifest.json` records its exact file list and SHA-256.

## Conclusion

The pilot demonstrates usable, tool-free contact predictions but does not approach
the matched MarinFold contact source for Helico on this small cohort. It also
exposes a material reasoning-budget failure mode. The partial second round has
no truncations but remains far below the matched MarinFold scores on its small
cohort. The broader round remains unfinished pending account funding and is needed
before making a benchmark-level claim; no full-3D folding or contamination-free
generalization claim follows from these contact scores.
