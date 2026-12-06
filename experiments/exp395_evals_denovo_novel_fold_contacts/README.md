---
marinfold_experiment:
  issue: 395
  title: "exp: purpose-trained contacts vs LLM agents on eight de novo novel folds"
  kind: evals
  branch: exp395/denovo-novel-folds
---

# exp: purpose-trained contacts vs LLM agents on eight de novo novel folds

**Issue:** [#395](https://github.com/Open-Athena/MarinFold/issues/395) · **Kind:** `evals` · **Branch:** `exp395/denovo-novel-folds`

## Question

On de novo designed proteins whose topologies do not occur in nature, how far apart are a
purpose-trained contact model and an LLM agent reasoning from the sequence alone?

Every protein in the current eval set is natural and deposited before these models were trained, so
a high score there can always be recall rather than reasoning. The eight **NF folds** (7BPL, 7BPM,
7BPN, 7BPP, 7BQB, 7BQC, 7BQD, 7BQE — 66 to 116 residues, one paper, solution NMR) remove that
explanation: the topologies are novel by construction.

## Hypothesis

**The gap narrows on designed proteins.** An agent reasoning about helix packing has no memorised
fold to fall back on, and designs are idealised — regular secondary structure, optimised cores — so
heuristics should work better on them than on natural proteins.

## Approach

- **`cf-mfold`** — this repo's 1.5 B contacts-v1 model through a native CUDA port of its `pairwise`
  readout, at K = 1, 8 and 32 document realisations, **four seeds each**. The pairwise readout is one
  prefill plus one batched step, so a protein costs two forward passes a realisation.
- **Agents** — Claude Fable 5.2 and Gemini 4 Neon under a fixed prompt, shell access and no network
  tools, each protein presented under an anonymous ID so the structure cannot be looked up by name.
  Both ran **three sessions a protein** — 24 sessions each. 🔴 **Gemini did not in the first version
  of this experiment**: it had three on two proteins and a single session on five, so five of its
  eight cells were one draw against Fable's mean of three. Filling those in changed the answer, as
  below.
- **Metric** — this repo's own: precision in the top L/5 ranked pairs over residue pairs
  `|i - j| >= 6`, L the full input length. Scored against **pyconfind native-only** contacts
  (~0.9 contacts a residue; glycine never in contact).

🔴 **Every column below is the same metric against the same truth.** The first version of this table
mixed them — the model on ConFind's *full* truth (all 18 substitutable amino acids and their
rotamers at every position, ~2.6 contacts a residue) and the agents on the native one. That inflates
the model's column by about 0.05 and compares nothing. The full-truth figure is reported separately,
below the table, rather than beside the agents.

## Results

`uv run summarise.py --paired` reproduces every figure here from `data/per_target.csv`.

| target | L | cf-mfold ×1 | cf-mfold ×8 | cf-mfold ×32 | Fable 5.2 | Gemini 4 Neon |
|---|---:|---:|---:|---:|---:|---:|
| 7BPL | 100 | 0.625 | 0.650 | 0.675 | 0.333 | 0.367 |
| 7BPM | 66 | 0.923 | 0.981 | **1.000** | 0.692 | 0.795 |
| 7BPN | 114 | 0.602 | 0.705 | 0.727 | 0.121 | 0.167 |
| 7BPP | 99 | 0.776 | 0.855 | 0.842 | 0.456 | 0.368 |
| 7BQB | 96 | 0.947 | 0.908 | 0.947 | 0.298 | 0.404 |
| 7BQC | 116 | 0.783 | 0.837 | 0.880 | 0.145 | 0.203 |
| 7BQD | 78 | 0.617 | 0.633 | 0.633 | 0.044 | 0.067 |
| 7BQE | 101 | 0.525 | 0.750 | 0.762 | 0.617 | 0.433 |
| **mean** | | **0.725** | **0.790** | **0.809** | **0.338** | **0.350** |

Gemini 4 Carbon ran on two of the eight only and is left out of the mean; where it ran it scored
0.233 (7BPL) and 0.808 (7BPM). On ConFind's **full** truth `cf-mfold ×8` scores **0.840** on this
set — given only so these eight can be matched against tables elsewhere that use the full truth.

### The hypothesis is wrong

The gap does not narrow. Paired across the eight:

| | difference | sd | resolves to | |
|---|---:|---:|---:|---|
| model − Fable | +0.451 | 0.196 | ±0.138 | resolved |
| model − Gemini | +0.439 | 0.158 | ±0.111 | resolved |
| Fable − Gemini | −0.012 | 0.099 | ±0.070 | **not resolved** |

The model is **2.25×** the stronger agent, and that gap is three to four times its own resolution —
the one thing in this table that is firmly established. The ratio is close to what the same
comparison gives on a broader 38-protein de novo set (0.835 against 0.437) and on the natural eval
set, so it looks like a property of the task rather than of these eight.

🔴 **The two agents are NOT distinguishable, and the first version of this experiment said they
were.** On the unequal sample Fable read 0.338 against Gemini's 0.299 and the write-up treated Fable
as the better agent — including by pairing the model against it. At three sessions each the order
**swaps** (0.338 against 0.350) and the difference is −0.012 against a resolution of ±0.070, which
resolves nothing. Gemini gained +0.051 entirely on the five proteins that had been a single draw,
and every one of the eleven new sessions scored above the single session it was added to. A mean of
one is not a mean.

### The agents are bimodal, not uniformly weak

Fable scores **0.692 on 7BPM and 0.617 on 7BQE** — respectable — and **0.044 on 7BQD and 0.121 on
7BPN**. The model's own range on the same eight is 0.633 to 0.981, far narrower. So the agent is not
applying a weak method evenly; it succeeds on some folds and fails completely on others, which is
what reasoning from secondary-structure heuristics looks like when the topology does not fit the
heuristic.

**7BQD is the hardest for everything and hardest by far for the agents** — 0.633 for the model,
0.044 and 0.067 for the two agents, and those two held up at three sessions each. It is the knotted fold, which is precisely the case where a
plausible-looking helix-packing argument puts the contacts in the wrong place.

### Contact maps: where the agents go wrong

![contact maps, cf-mfold against Gemini 4 Neon](plots/contact_maps_gemini-4-neon-high.png)

One panel a protein, split on the diagonal — **cf-mfold above, the agent below**, the same truth in
grey on both sides, only the top L/5 drawn because that is what the metric scores. `plot_maps.py`
renders it for either agent.

The table says the agents score a third of what the model does. The map says *how*, and it is not
that their predictions are scattered noise:

- **The agents' wrong calls run in short diagonal streaks.** Look at 7BPN, 7BQC and 7BQD below the
  diagonal — the orange sits in contiguous runs parallel to the main diagonal. That is the signature
  of predicting a *register*: committing to "this stretch packs against that stretch" and being
  wrong about which stretch. Counted rather than eyeballed, 22% of Fable's wrong calls sit adjacent
  to another wrong call along a diagonal, against 13% of the model's (101 and 30 wrong calls over
  the eight, so this is a tendency and not a tight statistic).
- **Where they are right, they are right in the same places the model is.** 7BPM and 7BQE below the
  diagonal pick up the same clusters as above it. The agents find the obvious long-range pairings
  and then fill the rest of their quota with plausible-looking register guesses.
- **7BQD, the knot, is the clearest failure.** The agent's calls are almost all orange and almost
  all in the bottom-left corner — a confident, contiguous, entirely wrong packing — while the model
  scatters its hits across the real contact clusters. A knot is exactly the topology that defeats a
  helix-packing argument, and the map shows the argument being made anyway.

### Ensembling pays to K = 8 and then stops

The contacts-v1 document carries two nuisances the model was trained over — where the residue
numbering starts in a 2000-index ring, and the order of the sequence statements. Averaging
`P(contact)` over K draws of them is worth **+0.065 from K = 1 to K = 8**.

🔴 **The further +0.019 to K = 32 is inside the noise and is not a gain.** The per-protein
seed-to-seed sd at K = 8 is **0.040 median and 0.090 at worst**, so a single protein's cell is good
to about a tenth, not to the third digit printed. Only the K = 1 → 8 step clears it.

## Caveats

- **Eight proteins resolve very little.** Only the model-agent gap clears its resolution. No two
  adjacent cf-mfold columns do, and neither do the two agents — which is how the first version of
  this experiment came to report an agent ordering that reversed once the sampling was equalised.
- **Gemini's web search cannot be disabled** in the harness it ran through, so every transcript was
  audited for searches and network calls; none were found.
- Agent cells are a mean over three sessions, which is noisier than the model's four seeds. Three is
  still few: Gemini's per-protein session sd runs to 0.1 on this set, so a cell is good to roughly
  ±0.06 at best.
- The eight are all from one paper and all solution-NMR. They are novel folds, but they are not a
  random sample of design space.

## Conclusion

Designed proteins with novel topologies do not close the gap between a purpose-trained contact model
and an LLM agent — the model is 2.25× the stronger agent, on folds neither can have memorised. The
two agents are not separable from each other at this sample size. What
the de novo setting does reveal is the *shape* of the agents' failure: bimodal rather than uniform,
near-total on a knot, and best on the small helical bundle that most resembles a textbook case.

A natural follow-up is whether the agents' per-protein successes are predictable from the fold's
secondary-structure content, which would say whether the heuristic is identifiable in advance.

The methodological lesson is cheaper to state than it was to learn: **equalise the sampling before
comparing, not after.** Five of Gemini's eight cells were a single session, which was enough to
invert the agent ordering and was not visible in a table of means.

## Files

| | |
|---|---|
| `summarise.py` | the tables and statistics above, from the CSV |
| `plot_maps.py` | the contact maps, `--model=` for either agent |
| `plots/` | the rendered maps, one per agent |
| `data/per_target.csv` | per target and predictor: P@L/5, L/2, L on both truths, run count, seed sd |
