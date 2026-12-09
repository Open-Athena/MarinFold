---
marinfold_experiment:
  issue: 391
  title: 'exp: prompt variants for LLM-agent contact prediction from sequence'
  kind: evals
  branch: exp391/llm-agent-prompt-variants
---

# exp: prompt variants for LLM-agent contact prediction from sequence

[Issue #391](https://github.com/Open-Athena/MarinFold/issues/391) · [Summary PDF](plots/summary.pdf) · companion to [#389](https://github.com/Open-Athena/MarinFold/issues/389) (`var_core` across five agents) · [Raw session outputs](https://huggingface.co/datasets/sokrypton/marinfold-llm-agent-contacts/tree/main/exp391_predictions) · Updated 2026-12-05

**Once the contact definition is right, how the prompt tells the agent to work barely matters, and repeating sessions of one prompt stops paying after about five.** On eval-val, rewriting the user's original prompt from a C-beta definition to the side-chain definition, and then letting a Claude Fable 5.2 agent rewrite it from scores and an error analysis, took six development proteins from **0.370 to 0.473** all-range P@L/5 on full ConFind truth (**0.245 to 0.325** on MarinFold's native-only truth); the agent-written prompt (`auto1`) held up on ten held-out proteins (0.499 against the side-chain rewrite's 0.390). On the 20 eval-test proteins, `auto1` scores **0.464 / 0.290** (full / native) and the same prompt with its whole method removed (`simple`) **0.452 / 0.290**, within session-to-session noise; three one-line method variants land between 0.424 and 0.459 full. Ten `simple` sessions merged by vote peak at **0.522 / 0.324** at five to six sessions, still below one MarinFold rollout (0.558 / 0.427); the merge rule hardly matters, and sessions of different prompts disagree no more than sessions of one prompt. Opus 5.5 scores about 0.11 lower than Fable with either prompt.

## Question and hypothesis

How much does the prompt matter for an LLM agent predicting side-chain contacts from one sequence: the definition it states, the method it prescribes, a prompt written by an agent from error analysis, or none at all? And how much do repeated sessions merged by vote add? The expectation was that stating the definition accurately matters most, that method instructions then move the score by less than session noise, and that voting saturates after a few sessions because sessions of one prompt share their mistakes.

## Approach

Everything not described here (session setup, anonymisation, truths, metric, MarinFold reference) is as in [#389](https://github.com/Open-Athena/MarinFold/issues/389): headless Claude Code sessions (`claude -p`, effort high, tools Bash/Read/Write) that write a ranked list of round(1.9 L) pairs, scored by a port of exp89's `compute_metrics.py` ([`score.py`](score.py)) against exp245's native-only pyconfind truth and ConFind's default full mode (all 18 amino acids and rotamers at every position, [`confind_truth.py`](confind_truth.py)).

### Prompts

All in [`prompts/`](prompts/), in the order they were written.

| prompt | what it is |
|---|---|
| [`v3`](prompts/v3.txt) | The user's original prompt: secondary structure, topology, then contacts, with a **C-beta < 8 Å** definition and a scoring table for ladder and packing pairs |
| [`sc`](prompts/sc.txt) | v3 with the definition replaced by MarinFold's **side-chain** one (pyconfind, about one contact a residue, glycine never, polar pairs count, only the residue straight across a ladder, not its diagonal neighbours) |
| `sc_half` | `sc` asked for 0.5 L pairs instead of 1.9 L (so P@L is capped at 0.5) |
| [`sc3d`](prompts/sc3d.txt) | `sc` plus: build a coarse 3D C-alpha/C-beta model and read contacts from it |
| [`sc_cons`](prompts/sc_cons.txt) | `sc` plus: score three topologies and rank by consensus |
| [`sc_core`](prompts/sc_core.txt) | `sc` plus: rank buried core pairs between elements highly, demote 12-23 separations |
| [`sc_min`](prompts/sc_min.txt) | the definition and rules only, about 240 words, no procedure |
| [`auto1`](prompts/auto1.txt) | written by a Fable 5.2 agent given the prompts above, their scores and an error breakdown ([brief](prompts/prompt_writing/round1_brief.md), [rationale](prompts/prompt_writing/round1_rationale_auto1.md)): fold recognition first, scores that follow evidence, register parity, helix geometry rules |
| [`loop2`](prompts/loop2.txt), [`loop3`](prompts/loop3.txt) | two further agent revisions from an automated loop ([`refine_loop.py`](prompts/prompt_writing/refine_loop.py), the driver as it was run, kept as a record: it calls uncommitted working copies of the runner and metric, so it does not run from this directory): each round runs the best prompt on ten dev proteins, writes a brief with the scores and diagnostics, and asks a Fable agent for a revision; the objective is the mean of full-ConFind all-range P@L/5, L/2 and L ([briefs and rationales](prompts/prompt_writing/)). loop2 replaced auto1's native-definition text with the full-ConFind one and moved to bands of contacts; loop3 merged the two |
| [`simple`](prompts/simple.txt) | `auto1` with its method removed: the same header, scoring note, definition, rules, output format and final message, and in place of the procedure only *"Work out which residue pairs are in contact and write them, ranked from most to least confident, to the file below. How you get there is up to you; Python is available."* |
| [`var_alt`](prompts/var_alt.txt), [`var_topo`](prompts/var_topo.txt), [`var_3d`](prompts/var_3d.txt) | `simple` plus one sentence of method: at least three candidate folds with contacts ranked by summed probability (`var_alt`); explicit topology first (`var_topo`); build a 3D model and read contacts off it (`var_3d`). [`var_core`](prompts/var_core.txt) (burial first) is the fourth, run in #389 |

`auto1` and the prompts derived from it state MarinFold's native-only definition (one contact a residue, glycine never). The loop's brief described full-mode ConFind contacts, which is why loop2 rewrote the definition.

### Proteins and sessions

| set | proteins | used for |
|---|---|---|
| dev (eval-val) | 10: 7y54, 7tlh, 8dez, 8cba, 8dhj, 8ak2, 7yug, 8axj, 8baq, 8b4u (chain A) | prompt development; the first six only for v3 and the sc variants |
| held (eval-val) | 10: 7y5j, 8dx0, 7xcd, 7tjb, 7xlz, 8eo5, 8b2e, 7uvg, 8gmy, 7x3h | checking the chosen prompt once |
| test (eval-test) | the 20 of figure 3, as in #389 | frozen prompts only |
| orphan | 7BNY_B, 7AD5_A, 7KWW_A, 7MQQ_A, as in #389 | `auto1` and `simple`, two sessions each |

626 sessions in all ([`data/session_index.json`](data/session_index.json)); Claude Fable 5.2 unless stated, $1,381 in total ($2.45 a Fable session, $0.36-0.56 an Opus 5.5 session). Three earlier sessions that a later re-run overwrote in the same working directory are not included.

**Working directories.** The 190 development sessions on eval-val ran in working directories named by the PDB entry (`7tlh_A-0`), before directories were anonymised; one session's summary says the name "may have nudged" its recognition. Every test and orphan session ran in an anonymous directory (`workdir_name` in [`data/sessions.csv`](data/sessions.csv)).

## Results

### Development (eval-val)

Six dev proteins, two sessions each (`sc`: five), all-range ([`data/per_protein.csv`](data/per_protein.csv)):

| prompt | full P@L/5 | full P@L/2 | full P@L | full long P@L/5 | native P@L/5 | native P@L/2 | native P@L |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 (C-beta definition) | 0.370 | 0.314 | 0.238 | 0.381 | 0.245 | 0.194 | 0.134 |
| sc | 0.405 | 0.349 | 0.297 | 0.382 | 0.294 | 0.226 | 0.174 |
| sc_half (0.5 L pairs) | 0.439 | 0.349 | 0.187 | 0.381 | 0.314 | 0.221 | 0.111 |
| sc3d | 0.411 | 0.308 | 0.247 | 0.339 | 0.297 | 0.202 | 0.151 |
| sc_cons | 0.363 | 0.334 | 0.278 | 0.413 | 0.268 | 0.209 | 0.162 |
| sc_core | 0.394 | 0.334 | 0.292 | 0.393 | 0.263 | 0.206 | 0.173 |
| sc_min | 0.468 | 0.390 | 0.312 | 0.441 | 0.321 | 0.251 | 0.188 |
| **auto1** | **0.473** | 0.377 | 0.312 | **0.458** | **0.325** | 0.238 | 0.180 |
| loop2 | 0.470 | 0.373 | 0.306 | 0.420 | 0.294 | 0.216 | 0.168 |
| loop3 | 0.441 | 0.351 | 0.296 | 0.404 | 0.287 | 0.203 | 0.161 |

![Development prompts](plots/dev_prompts.png)

The definition was the largest single step (v3 to sc, +0.05 native P@L/5). Adding procedure to `sc` (3D model, consensus, core packing) did not help; removing it (`sc_min`) did as well as anything, which is what prompted the `simple` test below. On the loop's full ten dev proteins (objective = mean of full P@L/5, L/2, L): sc 0.336, **auto1 0.390**, loop2 0.382, loop3 0.363, so the loop stopped after two rounds without beating auto1. On the ten held-out proteins auto1 scored 0.499 / 0.416 / 0.344 (full P@L/5 / L/2 / L) against sc's 0.390 / 0.340 / 0.312.

### Evaluation (20 eval-test proteins, frozen prompts)

One session, mean over each protein's sessions, proteins weighted equally ([`data/summary.csv`](data/summary.csv)):

| prompt | model | sessions | full P@L/5 | full P@L/2 | full P@L | full long P@L/5 | native P@L/5 | native P@L/2 | native P@L |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| simple | Fable 5.2 | 200 | 0.452 | 0.390 | 0.329 | 0.393 | 0.290 | 0.231 | 0.180 |
| auto1 | Fable 5.2 | 40 | 0.464 | 0.393 | 0.331 | 0.402 | 0.290 | 0.220 | 0.177 |
| var_alt | Fable 5.2 | 20 | 0.459 | 0.372 | 0.316 | 0.366 | 0.314 | 0.226 | 0.178 |
| var_topo | Fable 5.2 | 20 | 0.432 | 0.358 | 0.304 | 0.348 | 0.271 | 0.203 | 0.168 |
| var_3d | Fable 5.2 | 20 | 0.424 | 0.346 | 0.283 | 0.328 | 0.281 | 0.194 | 0.153 |
| *var_core (#389)* | *Fable 5.2* | *60* | *0.463* | *0.402* | *0.334* | *0.389* | *0.303* | *0.232* | *0.180* |
| simple | Opus 5.5 | 60 | 0.336 | 0.273 | 0.217 | 0.270 | 0.201 | 0.149 | 0.110 |
| auto1 | Opus 5.5 | 40 | 0.339 | 0.289 | 0.235 | 0.283 | 0.215 | 0.165 | 0.122 |
| *MarinFold single rollout* | | | *0.558* | *0.572* | *0.520* | *0.554* | *0.427* | *0.442* | *0.402* |
| *MarinFold consensus (100)* | | | *0.875* | *0.808* | *0.706* | *0.808* | *0.804* | *0.711* | *0.550* |

![Test prompts](plots/test_prompts.png)

`simple` and `auto1` are indistinguishable (0.452 against 0.464 full, equal native; per protein the two differ by up to 0.18, in both directions). Asking for an explicit topology or a 3D model costs a little (0.03-0.04 full), as `sc3d` did in development; the burial-first (`var_core`, #389) and candidate-folds (`var_alt`) sentences match `auto1`. Opus 5.5 is 0.11-0.12 below Fable with either prompt. On the four orphans (two sessions each) `simple` scores 0.298 / 0.233 and `auto1` 0.236 / 0.161.

### Voting

Ten `simple` sessions on every test protein, merged k at a time (mean over k-subsets; [`data/vote_curves.csv`](data/vote_curves.csv)):

| sessions merged | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full P@L/5 | 0.452 | 0.491 | 0.506 | 0.512 | 0.519 | **0.522** | 0.520 | 0.520 | 0.518 | 0.511 |
| full P@L | 0.329 | 0.348 | 0.363 | 0.369 | 0.373 | 0.375 | 0.378 | 0.379 | **0.380** | 0.379 |
| native P@L/5 | 0.290 | 0.309 | 0.316 | 0.318 | 0.324 | **0.324** | 0.323 | 0.321 | 0.320 | 0.311 |

![Vote curve](plots/simple_vote_curve.png)

The second session adds most of what voting gives; past five, P@L/5 drifts down while P@L creeps up to eight. Opus 5.5 gains less: `simple` 0.336, 0.354, 0.364 at one to three sessions.

**Merge rules** ([`data/merge_rules.csv`](data/merge_rules.csv)): eight ways of merging five `simple` sessions, on all 20 proteins, full truth P@L/5 / L/2 / L: vote with rank tiebreak 0.523 / 0.441 / 0.376; Borda 0.525 / 0.445 / 0.378; agreement-weighted sessions 0.524 / 0.440 / 0.376; vote over each session's top L 0.523 / 0.445 / 0.376; Borda over top L 0.520 / 0.443 / 0.369; vote over top L/2 0.518 / 0.437 / 0.349; reciprocal rank 1/(r+L/5) 0.512 / 0.444 / 0.376 and 1/(r+10) 0.502 / 0.437 / 0.373. All within about 0.02. Knowing which single session is best on each protein would add only about 0.02 over a five-session vote: the combined top-L lists hold too few true contacts for any merge rule to recover more.

**Mixing prompts** ([`mix.py`](mix.py), [`data/prompt_mix.csv`](data/prompt_mix.csv); full P@L/5 / L/2 / L): four sessions, one each of var_core, var_alt, var_topo and var_3d, merge to 0.495 / 0.430 / 0.360, against 0.521 / 0.436 / 0.370 for four `simple` sessions; two `auto1` plus two `simple`, 0.533 / 0.452 / 0.375. Sessions of different prompts overlap about as much as sessions of one prompt (mean top-L Jaccard 0.26 against 0.28), so the method sentence does not make sessions independent; the weaker variants just pull the mix down.

## Caveats

- **Development was small and partly contaminated by directory names.** The v3 and sc-variant comparisons rest on six proteins, two sessions each, where one protein's sessions often differ by 0.1-0.3; the dev sessions ran in PDB-named directories. The held-out check and every test result do not have either problem.
- **auto1 was written against native-truth numbers.** Its brief reported native-only scores and described the native definition; the loop after it optimised full ConFind. Both truths are reported throughout.
- **sc_half** asks for 0.5 L pairs, so its P@L is capped at 0.5.
- **Network.** The Claude sessions' Bash could reach the network; the prompt forbids it, and it was not audited.
- **Timings** were not recorded for these sessions, so there is no `data/timings.csv`; `run_sessions.py` now writes one row per session in the root AGENTS.md schema.
- [`mix.py`](mix.py) reads `var_core`'s first test sessions from exp389's `predictions/` (run exp389's `fetch_predictions.py` first).

## Files

```
prompts/<prompt>.txt                               every prompt ({ID} {SEQUENCE} {N} placeholders); sc_half uses sc.txt
prompts/prompt_writing/                            the prompt-writing agent's briefs and rationales, and the loop driver
predictions/<prompt>/<model>/<dev|held|test|orphan>/<target>_run<k>/   (not in git: fetch_predictions.py downloads it)
    contacts.txt  script.py  final_message.md      each session's raw outputs (local paths removed)
data/targets.csv                                   44 proteins: set, PDB/chain, L, MSA depth, anonymous ID, sequence
data/session_index.json                            every session: prompt, model, run, pairs asked, directory naming, cost
data/truth_confind_full.jsonl                      full-mode ConFind truth for all 44
data/truth_confind_native_orphans.jsonl            native truth for the orphans (others: exp245's file)
data/sessions.csv per_protein.csv summary.csv vote_curves.csv merge_rules.csv    score.py
data/prompt_mix.csv                                mix.py
data/marinfold_reference.csv                       exp277 rollouts re-scored on both truths (test proteins)
run_sessions.py fetch_predictions.py confind_truth.py score.py mix.py plot.py
plots/*.png plots/summary.pdf
```

The raw session outputs (626 sessions, about 10 MB of text) are not in git, as experiments/AGENTS.md asks for prediction dumps: they are the public dataset [`sokrypton/marinfold-llm-agent-contacts`](https://huggingface.co/datasets/sokrypton/marinfold-llm-agent-contacts), folder `exp391_predictions/`, downloaded anonymously at a pinned revision by `fetch_predictions.py`. Rebuild every table and plot: `uv run python fetch_predictions.py && (cd ../exp389_evals_llm_agent_sequence_contacts && uv run python fetch_predictions.py) && uv run python score.py && uv run python mix.py && uv run python plot.py`.
