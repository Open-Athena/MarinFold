---
marinfold_experiment:
  issue: 389
  title: 'exp: LLM agents predicting contacts from sequence alone (var_core prompt)'
  kind: evals
  branch: exp389/llm-agent-contacts
---

# exp: LLM agents predicting contacts from sequence alone (var_core prompt)

[Issue #389](https://github.com/Open-Athena/MarinFold/issues/389) · [Summary PDF](plots/summary.pdf) · [Raw session outputs](https://huggingface.co/datasets/sokrypton/marinfold-llm-agent-contacts/tree/main/exp389_predictions) · Updated 2026-12-05

**General-purpose LLM agents, given one sequence and a shell, recover a real but limited share of side-chain contacts, and none reaches a single MarinFold rollout.** On the 20 eval-test proteins of figure 3, the best agent (Claude Fable 5.2) scores **0.463** all-range P@L/5 against full ConFind contacts and **0.303** against MarinFold's native-only truth, where one MarinFold rollout scores **0.558 / 0.427** and the 100-rollout consensus **0.875 / 0.804**. Gemini 4 Neon (0.356 / 0.198) and Claude Opus 5.5 (0.357 / 0.230) tie well behind it, then Gemini 4 Carbon (0.333 / 0.189) and Claude Opus 5 (0.255 / 0.154). The one place the agents lead is shallow alignments: on the three test proteins with fewer than 100 MSA sequences Fable scores 0.308 / 0.164 against a single rollout's 0.130 / 0.078. Merging sessions by vote helps little on the test set (three Fable sessions: 0.525 / 0.339) but keeps helping on four orphan proteins with no relatives, rising from 0.303 to about 0.39 full at eight to nine sessions.

## Question and hypothesis

How well do LLM agents predict side-chain contacts from a single sequence with no MSA, no structure-prediction or alignment tools and no web access, scored exactly as MarinFold is? The expectation was that an agent reasoning about burial periodicity and fold topology would recover a useful fraction of long-range contacts but fall short of a single MarinFold rollout, and that merging independent sessions would recover some of the gap.

## Approach

**Prompt.** One prompt, [`prompts/var_core.txt`](prompts/var_core.txt). It gives the sequence under an anonymous ID, how the list is scored (cuts at L/5, L/2, L), MarinFold's contact definition with practical guidance (tight side-chain contacts, about one per residue, three quarters long range, glycine rarely, a third polar or salt-bridge pairs), the rules (sequence only; memory of protein families allowed but must be declared; no web, databases, structure prediction or alignment tools), and one line of method: *start from burial - decide which residues are buried from the periodicity of each segment - then which buried faces pack against each other, and add surface contacts (salt bridges, cross-strand polar pairs) afterwards.* The session writes exactly N = round(1.9 L) ranked pairs, the script that produced them, and a short summary saying whether it recognised the protein and what topology it assumed.

**Sessions.** Each session is one headless agent run in its own working directory ([`run_sessions.py`](run_sessions.py)):

| Model | CLI | Setting | Sessions per protein (test / orphan) | Sessions | Cost |
|---|---|---|---|---:|---|
| Claude Fable 5.2 (`claude-fable-5-2`) | Claude Code `claude -p`, tools Bash/Read/Write | effort high, $5 cap | 3 / 10 | 100 | $253 ($2.53 a session) |
| Claude Opus 5.5 (`claude-opus-5-5`) | same | effort high | 3 / 3 | 72 | $27 ($0.38) |
| Claude Opus 5 (`claude-opus-5`) | same | effort high | 3 on 12 proteins, 1 on 8 / 3 | 56 | $138 ($2.47) |
| Gemini 4 Neon (`gemini-4-neon-high`) | Antigravity `agy -p` | high | 1 / 1 | 24 | subscription quota, 360k tokens a session |
| Gemini 4 Carbon (`gemini-4-carbon-high`) | same | high | 1 / 1 | 25 | quota, 441k tokens a session |

Each protein gets the ID `protein_<sha1(target)[:6]>` and a working directory of the same name, so nothing a session can see names the PDB entry. One Carbon session (7KWW, run 0) ended after its analysis without writing a contacts file; it is kept as `failed` and the protein was rerun (run 1).

**Web access.** The Claude sessions' Bash can reach the network; the prompt forbids it. Antigravity's `search_web` tool is server-side grounding and could not be switched off: a deny rule on `read_url(*)` and the terminal sandbox were both tried, and a test session still searched and fetched. So every Gemini transcript (the session's conversation database) was searched for grounded-search results and network calls (`curl`, `wget`, `urlopen`, `requests.get`, rcsb.org, uniprot.org, ebi.ac.uk). All 49 Gemini sessions are clean; the result is in `web_audit` in [`data/sessions.csv`](data/sessions.csv). (A first version of the audit matched `curl ` anywhere and flagged six Carbon sessions; every hit was prose such as "fingers curl from +y to +z" from the right-hand rule, so the patterns now require a command form.)

**Proteins.** The 20 eval-test proteins of the figure-3 set (exp325; sequences, resolved residues and native truth from exp245), and four orphan proteins with no detectable relatives in UniProt, which MarinFold has no predictions for: 7BNY chain B (EMCV 2A), 7AD5 (fungal effector AvrLm5-9), 7KWW (phage PlyCB) and 7MQQ (rust effector AvrSr50). An orphan's input sequence is its observed chain. [`data/targets.csv`](data/targets.csv) lists all 24 with MSA depth where exp245 has it.

**Truths.** Both from pyconfind 0.6.0 with exp74's settings on RCSB's `-assembly1` mmCIF, exp245's source (first model, the one chain, ligands and waters removed, `assembly=None`, contact distance 3.0, dcut 25, clash 2.0; the asymmetric unit when assembly 1 does not contain the chain, which happens for 7BNY chain B), built by [`confind_truth.py`](confind_truth.py):

- **native** - `native_only=True`, MarinFold's setting: only the residue actually present is placed, so glycine never has a contact (about 0.9 contacts a residue). Test proteins use exp245's published file unchanged; the rerun reproduces it to 1e-15.
- **full** - `native_only=False`, ConFind's default: all 18 substitutable amino acids and their rotamers are placed at every position, so contact degree belongs to the backbone position (about 2.6 contacts a residue). On pyconfind's own golden files (1CRN, 1EJG, 1UBQ) this mode is byte-identical to the ConFind C++ binary. 96% of native contacts are also full contacts.

A prompt that names the native definition is still scored on both: the native truth penalises any prediction involving glycine or a residue whose own side chain happens to point away, which is a property of the single residue present rather than of the fold.

**Metric.** [`score.py`](score.py) is a line-for-line port of exp89's `compute_metrics.py`: candidates are pairs of resolved residues, |i-j| >= 6 (all) or >= 24 (long), precision at the top L, L/2, L/5 and R, and AUC, with a stable mergesort. A session's list is turned into scores in rank order (unlisted pairs 0). The MarinFold reference ([`data/marinfold_reference.csv`](data/marinfold_reference.csv)) is exp277's published contact rollouts for the same proteins from the public HF bucket (`data/exp325-writeup-analysis/exp277-step266344/v6-ptm-ranking/contact_rollouts`), re-scored with the same code on both truths: "single" is the mean over the 100 rollouts, "consensus" their vote matrix. Ported this way, the native-truth R-precision reproduces the published values to 8e-17.

**Voting.** Sessions are merged by how many lists name a pair, ties broken by summed `(n - rank) / n`; curves average over every k-subset (at most 30 sampled).

## Results

All numbers: proteins weighted equally, each protein's score the mean over its single sessions ([`data/summary.csv`](data/summary.csv)).

### 20 test proteins

| | full P@L/5 | full P@L/2 | full P@L | full long P@L/5 | full AUC | native P@L/5 | native P@L/2 | native P@L | native long P@L/5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fable 5.2** | **0.463** | **0.402** | **0.334** | **0.389** | 0.589 | **0.303** | **0.232** | **0.180** | **0.232** |
| Gemini 4 Neon | 0.356 | 0.308 | 0.249 | 0.278 | 0.563 | 0.198 | 0.162 | 0.129 | 0.137 |
| Opus 5.5 | 0.357 | 0.278 | 0.229 | 0.258 | 0.557 | 0.230 | 0.164 | 0.121 | 0.168 |
| Gemini 4 Carbon | 0.333 | 0.257 | 0.214 | 0.273 | 0.554 | 0.189 | 0.141 | 0.110 | 0.154 |
| Opus 5 | 0.255 | 0.226 | 0.179 | 0.227 | 0.543 | 0.154 | 0.123 | 0.093 | 0.134 |
| *MarinFold single rollout* | *0.558* | *0.572* | *0.520* | *0.554* | *0.601* | *0.427* | *0.442* | *0.402* | *0.429* |
| *MarinFold consensus (100)* | *0.875* | *0.808* | *0.706* | *0.808* | *0.792* | *0.804* | *0.711* | *0.550* | *0.746* |

AUC is low for every agent because a session scores only its 1.9 L listed pairs and every other pair ties at zero; read the precision columns.

Fable is ahead of every other agent at every cut on both truths. Head to head on full P@L/5, Neon beats Fable's mean on 4 of the 20 proteins, Carbon on 3, Opus 5 on 2 and Opus 5.5 on 1. Opus 5 costs about what Fable does per session and scores lowest.

![P@L/5 by model](plots/models_p_l5.png)

Per protein, full ConFind all-range P@L/5 (sorted by length; [`data/per_protein.csv`](data/per_protein.csv) has every metric):

| target | L | MSA depth | Fable 5.2 | Neon | Opus 5.5 | Carbon | Opus 5 | MarinFold single | MarinFold consensus |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8hxs_A | 100 | 5612 | 0.98 | 0.95 | 0.92 | 0.80 | 0.72 | 0.75 | 0.95 |
| 8tls_A | 116 | 7269 | 0.72 | 0.26 | 0.51 | 0.39 | 0.25 | 0.67 | 1.00 |
| 8sxs_A | 126 | 6708 | 0.08 | 0.24 | 0.23 | 0.28 | 0.09 | 0.76 | 0.96 |
| 8ti5_A | 134 | 3516 | 0.58 | 0.35 | 0.55 | 0.23 | 0.42 | 0.42 | 0.81 |
| 8wj5_A | 140 | 49 | 0.35 | 0.50 | 0.29 | 0.21 | 0.19 | 0.14 | 0.61 |
| 8t4c_A | 147 | 4880 | 0.67 | 0.66 | 0.39 | 0.72 | 0.41 | 0.81 | 0.97 |
| 8xjg_A | 153 | 13977 | 0.47 | 0.33 | 0.22 | 0.33 | 0.24 | 0.91 | 1.00 |
| 8qx6_A | 165 | 2646 | 0.60 | 0.36 | 0.29 | 0.30 | 0.32 | 0.66 | 1.00 |
| 8gm7_A | 170 | 32 | 0.48 | 0.21 | 0.37 | 0.41 | 0.33 | 0.16 | 0.56 |
| 8v6t_A | 172 | 1914 | 0.49 | 0.24 | 0.31 | 0.47 | 0.18 | 0.48 | 0.88 |
| 8u0x_A | 186 | 80 | 0.10 | 0.11 | 0.07 | 0.14 | 0.12 | 0.09 | 0.38 |
| 8rom_A | 202 | 6634 | 0.43 | 0.28 | 0.38 | 0.10 | 0.22 | 0.67 | 1.00 |
| 8qq1_A | 221 | 5339 | 0.57 | 0.59 | 0.51 | 0.52 | 0.34 | 0.86 | 1.00 |
| 9fce_A | 229 | 11504 | 0.41 | 0.40 | 0.37 | 0.33 | 0.24 | 0.73 | 1.00 |
| 8ew9_A | 248 | 255 | 0.30 | 0.24 | 0.20 | 0.20 | 0.12 | 0.16 | 0.67 |
| 8h5s_A | 260 | 12371 | 0.44 | 0.40 | 0.43 | 0.29 | 0.33 | 0.73 | 1.00 |
| 8ew1_A | 267 | 3961 | 0.36 | 0.30 | 0.23 | 0.23 | 0.08 | 0.60 | 0.98 |
| 8sv7_A | 276 | 8193 | 0.41 | 0.20 | 0.35 | 0.18 | 0.18 | 0.45 | 1.00 |
| 8xf9_A | 283 | 3950 | 0.36 | 0.36 | 0.29 | 0.34 | 0.09 | 0.71 | 0.98 |
| 8qpj_A | 300 | 660 | 0.44 | 0.15 | 0.23 | 0.17 | 0.22 | 0.39 | 0.75 |

Fable against one MarinFold rollout, protein by protein: higher on 9 of 20 (full) and 6 of 20 (native). The agents' advantage is at shallow alignment depth, where MarinFold single is weakest: on the three test proteins with MSA depth below 100 (8wj5, 8gm7, 8u0x), Fable scores 0.308 full / 0.164 native against a single rollout's 0.130 / 0.078 and the consensus's 0.515 / 0.337. The agents' clearest common failure is 8sxs, which every model misses and a single rollout gets at 0.76.

![Fable vs MarinFold single](plots/fable_vs_marinfold_single.png)

### Four orphans

| | full P@L/5 | full P@L/2 | full P@L | native P@L/5 |
|---|---:|---:|---:|---:|
| Fable 5.2 (10 sessions each) | 0.303 | **0.243** | **0.203** | 0.204 |
| Gemini 4 Neon (1 each) | **0.314** | 0.211 | 0.170 | **0.221** |
| Opus 5 (3 each) | 0.225 | 0.190 | 0.179 | 0.166 |
| Opus 5.5 (3 each) | 0.220 | 0.172 | 0.168 | 0.141 |
| Gemini 4 Carbon (1 each) | 0.197 | 0.143 | 0.132 | 0.075 |

| orphan | L | Fable 5.2 | Neon | Opus 5.5 | Carbon | Opus 5 |
|---|---:|---:|---:|---:|---:|---:|
| 7bny_B | 140 | 0.39 | 0.32 | 0.32 | 0.11 | 0.33 |
| 7ad5_A | 121 | 0.21 | 0.12 | 0.12 | 0.25 | 0.15 |
| 7kww_A | 62 | 0.31 | 0.58 | 0.25 | 0.25 | 0.28 |
| 7mqq_A | 113 | 0.30 | 0.23 | 0.18 | 0.18 | 0.14 |

Four proteins and one Gemini session each: Neon's lead at P@L/5 comes from 7KWW alone, and Fable is ahead deeper in the list.

### Voting

| Fable 5.2 sessions merged | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test, full P@L/5 | 0.463 | 0.507 | 0.525 | | | | | | | |
| test, native P@L/5 | 0.303 | 0.327 | 0.339 | | | | | | | |
| orphans, full P@L/5 | 0.303 | 0.332 | 0.340 | 0.360 | 0.375 | 0.371 | 0.396 | 0.391 | 0.395 | 0.391 |
| orphans, native P@L/5 | 0.204 | 0.235 | 0.246 | 0.255 | 0.266 | 0.265 | 0.286 | 0.281 | 0.285 | 0.279 |

([`data/vote_curves.csv`](data/vote_curves.csv), all models and cuts.) Three Fable sessions merged reach 0.525 full on the test set, still below one MarinFold rollout. On the orphans the curve keeps rising to eight or nine sessions (+0.09 full, +0.08 native over one session). Without relatives to recall, each session builds the fold differently, so their mistakes overlap less and voting cancels more of them; on the test proteins, where sessions often recognise a family, they likely recall the same fold and repeat the same errors. Merging Opus 5.5 sessions into Fable's lowered the score.

![Vote curves](plots/fable_vote_curves.png)

## Caveats

- **Memory, not leakage.** The agents may recognise a protein family from its sequence and recall its fold; the prompt allows this and requires the session to say so (`final_message.md` in every session directory of the [raw outputs](https://huggingface.co/datasets/sokrypton/marinfold-llm-agent-contacts/tree/main/exp389_predictions)). Nothing gives the PDB code, and no Gemini transcript shows a search, but a Claude session's network use was not audited.
- **Session counts differ.** Gemini has one session per protein, so its per-protein numbers are noisier than the Claude models' means over three. Opus 5 has three sessions on 12 test proteins and one on the other 8.
- **No timings.** These sessions were not timed per input, so there is no `data/timings.csv`; `run_sessions.py` now writes one row per session in the root AGENTS.md schema. Observed while running: a Gemini Neon session took about 15 minutes and a Carbon session about 30; Claude session times were not recorded.
- **Orphan truth.** Built here with exp245's pipeline, not part of exp245. 7BNY chain B is not in its assembly 1, so its truth comes from the asymmetric unit.

## Files

```
prompts/var_core.txt                                   the prompt, with {ID} {SEQUENCE} {N} placeholders
predictions/var_core/<model>/<test|orphan>/<target>_run<k>/      (not in git: fetch_predictions.py downloads it)
    contacts.txt                                       the session's ranked list, as written ("i j score", 1-based)
    script.py                                          the script the session wrote to produce it
    final_message.md                                   the session's closing summary (recognition, topology, confidence)
data/targets.csv                                       the 24 proteins: type, PDB/chain, L, MSA depth, anonymous ID, sequence
data/session_index.json                                every session: model, target, run, status, cost or tokens, web audit
data/truth_confind_full.jsonl                          full-mode ConFind truth, all 24 (gt_universe format, 0-based)
data/truth_confind_native_orphans.jsonl                native-only truth for the orphans (test natives: exp245's file)
data/sessions.csv  per_protein.csv  summary.csv  vote_curves.csv   score.py output
data/marinfold_reference.csv                           exp277 rollouts re-scored on both truths
run_sessions.py  fetch_predictions.py  confind_truth.py  score.py  plot.py
plots/*.png  plots/summary.pdf
```

The raw session outputs (277 sessions, about 5 MB of text) are not in git, as experiments/AGENTS.md asks for prediction dumps: they are the public dataset [`sokrypton/marinfold-llm-agent-contacts`](https://huggingface.co/datasets/sokrypton/marinfold-llm-agent-contacts), folder `exp389_predictions/`, and `fetch_predictions.py` downloads them anonymously at a pinned revision. Reproduce every table and plot: `uv run python fetch_predictions.py && uv run python score.py && uv run python plot.py`.
