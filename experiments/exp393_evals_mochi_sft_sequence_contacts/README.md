---
marinfold_experiment:
  issue: 393
  title: 'exp: Mochi-SFT on Sergey''s 20-protein sequence-only contact benchmark'
  kind: evals
  branch: exp393/mochi-sft-contacts
---

# exp: Mochi-SFT on Sergey's 20-protein sequence-only contact benchmark

[Issue #393](https://github.com/Open-Athena/MarinFold/issues/393) · [Summary PDF](plots/summary.pdf) · [Public raw artifacts](https://huggingface.co/buckets/open-athena/MarinFold/tree/data/exp393-mochi-sft-sequence-contacts) · Updated 2026-12-05

**Mochi-SFT has lower observed mean precision than all five archived general-purpose LLMs on all four headline metrics. This ordering holds for all three Mochi summaries.**

Requiring a completed agent session, Mochi-SFT scores **0.0317 P@L/5 and 0.0232 P@L/2** against native-only contacts, and **0.0732 / 0.0622** against full ConFind. Averaging available nonempty files within each protein gives **0.0390 / 0.0317 native** and **0.0990 / 0.0895 full**. Claude Fable 5.2's archived scores are 0.3026 / 0.2317 native and 0.4626 / 0.4019 full.

The experiment ran exactly 60 Mochi sessions (three per protein): **42/60 finished normally with contact files**, and **49/60 saved at least one parseable pair**. Failed sessions count as zero in the primary results. No Claude, Gemini or MarinFold inference was rerun. This is the exact 20-protein, anonymous-sequence `var_core` task from Sergey's [PR #392](https://github.com/Open-Athena/MarinFold/pull/392), frozen at `017a83f68cd940af5cd521e41d61f7977c68b034`.

## Question and hypothesis

How well does production Mochi-SFT predict sequence-only contacts compared with Sergey's existing Claude and Gemini agents under the same task prompt? The preregistered expectation was that Mochi could recover some contacts through reasoning and Python but might trail the strongest Claude agent and the archived MarinFold predictions. The checkpoint, targets, prompt, repeat count and generation limits were fixed before test scoring; no prompt or model selection used these results.

## Results

All-range contacts have sequence separation at least six. Entries average sessions within each protein, then give all 20 proteins equal weight. The two contact definitions are separate outcomes and must not be pooled.

| Model | Native P@L/5 | Native P@L/2 | Full P@L/5 | Full P@L/2 |
|---|---:|---:|---:|---:|
| Mochi · normal finish /60 | 0.0317 | 0.0232 | 0.0732 | 0.0622 |
| Mochi · saved files /60 | 0.0341 | 0.0269 | 0.0835 | 0.0746 |
| Mochi · available files | 0.0390 | 0.0317 | 0.0990 | 0.0895 |
| Claude Fable 5.2 | 0.3026 | 0.2317 | 0.4626 | 0.4019 |
| Claude Opus 5.5 | 0.2301 | 0.1642 | 0.3572 | 0.2780 |
| Claude Opus 5 | 0.1539 | 0.1233 | 0.2546 | 0.2255 |
| Gemini 4 Neon | 0.1982 | 0.1616 | 0.3561 | 0.3079 |
| Gemini 4 Carbon | 0.1890 | 0.1413 | 0.3329 | 0.2566 |
| MarinFold · 1 rollout | 0.4269 | 0.4420 | 0.5583 | 0.5721 |
| MarinFold · 100 rollouts | 0.8037 | 0.7115 | 0.8748 | 0.8080 |

![Model comparison](plots/model_comparison.png)

Mochi minus Claude Fable 5.2, in percentage points; 95% intervals use 20,000 paired protein-bootstrap draws (seed 393):

| Analysis | Metric | Difference (pp) | 95% interval (pp) | Mochi wins |
|---|---|---:|---:|---:|
| Completion required | native_all_L5 | -27.09 | [-34.76, -19.92] | 1/20 |
| Completion required | native_all_L2 | -20.84 | [-26.56, -15.90] | 0/20 |
| Completion required | full_all_L5 | -38.94 | [-47.47, -30.59] | 0/20 |
| Completion required | full_all_L2 | -33.97 | [-41.90, -27.10] | 0/20 |
| Available files | native_all_L5 | -26.36 | [-33.94, -19.22] | 2/20 |
| Available files | native_all_L2 | -19.99 | [-25.53, -15.14] | 0/20 |
| Available files | full_all_L5 | -36.35 | [-44.45, -28.13] | 1/20 |
| Available files | full_all_L2 | -31.24 | [-38.45, -24.80] | 0/20 |

![Paired differences](plots/paired_differences.png)

[data/per_protein.csv](data/per_protein.csv) contains every model/protein result. [data/summary.csv](data/summary.csv) and [data/paired_differences.csv](data/paired_differences.csv) include both all-range and long-range (separation at least 24) metrics at L/5, L/2 and L. Intervals measure variation across this set of proteins; they do not account for unequal repeat counts or all stochastic session uncertainty.

![Per-protein scores](plots/per_protein.png)

### Failures and format sensitivity

| Recorded failure | Attempts |
|---|---:|
| turn_budget | 7 |
| invalid_tool_call | 5 |
| http_error | 4 |
| empty_contacts | 1 |
| truncated | 1 |

The HTTP failures comprise 3 proxy timeouts (504) and 1 context-limit rejection (400). The latter occurred on `8v6t_A` run 0: 233,983 input tokens plus 30,553 requested output tokens exceeded the server's 262,144-token context. The frozen runner did not clamp its output request to the remaining context. These are harness limitations, and the affected attempts were preserved without retry.

All failed attempts remain in the denominator, including attempts that left a contact file before a later error. A normal final message with an empty or unparseable contact file is also a failure and scores zero. The primary result is therefore an end-to-end session score. No failed evaluation session was regenerated or selected using its score. [data/mochi_sessions.csv](data/mochi_sessions.csv) records status, parsed-pair count, unique valid-pair count and script availability for all 60 attempts.

As a post-hoc diagnostic requiring no new inference, scoring every saved nonempty contact file, including files from failed sessions, gives:

| Analysis | Native P@L/5 | Native P@L/2 | Full P@L/5 | Full P@L/2 |
|---|---:|---:|---:|---:|
| Saved contact files, failed sessions included | 0.0341 | 0.0269 | 0.0835 | 0.0746 |
| Available nonempty files per protein | 0.0390 | 0.0317 | 0.0990 | 0.0895 |

The available-file row follows the source study's averaging of scorable files: average every nonempty saved prediction within each protein, then weight all 20 proteins equally. **20/20 proteins have at least one such file**, from 49/60 attempts; an uncovered protein would still receive zero. This additional diagnostic was specified before contact accuracy was inspected, after checking the source's failure filtering. It conditions on file availability and can be optimistic if missing files are associated with difficult sessions. The preregistered primary and the saved-files /60 row retain the failure penalty. [data/available_paired_differences.csv](data/available_paired_differences.csv) contains the corresponding paired comparisons.

Output files are collected recursively by the requested anonymous basename. The source harness takes the first recursive glob match; this collector instead preserves the prompt's explicit output path when it exists, as the original Mochi runner did. There are 5 sessions with differing contact-file copies. If the requested path is absent, conflicting copies fail collection. This rule was set before scoring after finding two different script copies. Every candidate path and hash is recorded, and no choice depends on accuracy. This recovered 7 normal finishes that the initial runner had marked as missing contacts. Original outcomes and a separate hashed collection record are preserved; directory-placement recovery makes no model calls. The saved-contact analysis uses all 49 nonempty files and assigns zero to the remaining attempts, still averaging all three attempts for each protein. It does not condition on successful sessions.

The primary scorer exactly reproduces exp389: unlisted resolved pairs tie at zero, so a short list can receive accidental credit from the stable tie order. [data/sensitivity.csv](data/sensitivity.csv) also reports a stricter diagnostic that counts unlisted pairs as wrong; it leaves all four headline primary scores unchanged. Every nonempty Mochi file contains the requested number of ranked lines. Neither diagnostic replaces the preregistered primary result.

### Sergey's prompt variants (context only)

The separate exp391 study uses different prompts. Its archived `auto1` and `simple` results are included for context; Mochi was only evaluated on `var_core`.

| Prompt / model | Native P@L/5 | Native P@L/2 | Full P@L/5 | Full P@L/2 |
|---|---:|---:|---:|---:|
| auto1 / Claude Fable 5.2 | 0.2902 | 0.2205 | 0.4637 | 0.3925 |
| auto1 / Claude Opus 5.5 | 0.2146 | 0.1649 | 0.3386 | 0.2895 |
| simple / Claude Fable 5.2 | 0.2897 | 0.2313 | 0.4517 | 0.3896 |
| simple / Claude Opus 5.5 | 0.2010 | 0.1491 | 0.3363 | 0.2733 |

## Exact task and execution

The target manifest contains the same 20 test sequences, lengths (100–300 residues), anonymous IDs (`protein_` plus the first six characters of SHA1(target)) and requested pair count `round(1.9 L)` as exp389. The `var_core` template and saved user messages are byte-identical to the source after its original ID, sequence and N substitutions. Mochi's pinned native chat template removes the single trailing newline during serialization; the task text is otherwise unchanged. The four orphan proteins and every other eval-test protein are excluded. The model is not supplied with PDB accessions, ground truth, MSA information or this repository.

Mochi-SFT is the 535B-A23B production export `hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1`, served as `hero-sft-step400407` by the existing `/rav/hero-sft-step400407-bf16-b` job. The model identity was checked before every session. The tokenizer and native chat template are `marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`. Marin source reference: `14836af7a52c3dd8ed96215b5c123bb09cf918ad`. Server runtime and observed GB200 hardware are recorded in [data/server_metadata.json](data/server_metadata.json); no server restart, new GPU allocation or model-weight transfer was needed.

The shared server has no automatic tool parser. Requests therefore use `/v1/completions`, applying the pinned native template locally with thinking enabled and passing token IDs with **exactly one BOS**. Native Hermes tool calls are parsed locally and executed inside a dedicated Docker container with Python 3.12 and NumPy 2.2.6, no network, a read-only root filesystem and only its empty work directory mounted. Bash, Read and Write capabilities match the task's needs; all reasoning is retained between turns. The exact system prompt, tool schemas, image hash and generation configuration are in [data/protocol.json](data/protocol.json).

Each session permits 64 turns, at most 65,536 generated tokens per turn and 131,072 generated tokens total; temperature 1.0, top-p 0.95, top-k disabled. Seeds are `393000 + 100*target_index + run + turn`. The client timeout is configured to two hours per call and tool timeout to 120 seconds. The shared proxy additionally enforces a 600-second upstream response deadline; 3 attempts ended with HTTP 504 from that deadline and were retained without retry. The run began with ten concurrent sessions. Six additional clients later claimed unstarted sessions in reverse order; a final group of twelve clients claimed the remaining unstarted attempts. These scheduling changes increased concurrency to at most 28 on the existing server. Atomic session-directory creation prevents duplicate inference; model, prompts, seeds and budgets stayed fixed. Both dispatch records are preserved in [data/additional_dispatch.json](data/additional_dispatch.json) and [data/final_dispatch.json](data/final_dispatch.json). Three implementation smoke attempts used only a synthetic file-write task: the first detected missing server tool parsing, the second detected a missing local Jinja dependency, and the third passed. All are archived; none used a protein or contributed a score.

## Scoring and comparability

Ground truth is frozen from exp389: native-only labels are exp245's original file, and full labels are Sergey's full-ConFind file. Native-only uses the actual residue side chains; full ConFind considers substitutable amino acids and rotamers at each backbone position, making it a different and more permissive contact definition. Contacts require degree at least 0.001; candidates include only pairs of resolved residues. Budgets use the full input sequence length, floor(L/5) and floor(L/2), clamped to the available candidate count. Ranked contact-file order determines scores, duplicate pairs retain their first rank, and unlisted pairs have score zero with stable mergesort ties. Predicted numeric confidence values are not used to reorder the file.

The independent scorer reproduces **all 2,448 precision values from all 204 archived test sessions exactly at their published four-decimal precision**. A direct cross-check using Sergey's original pinned scorer also reproduces **all 588 precision values from Mochi's 49 nonempty files with zero difference at full precision**, recorded in [data/source_scorer_validation.json](data/source_scorer_validation.json). The 100-rollout MarinFold reference is reused from Sergey's table; its single-rollout row is the mean of 100 separate rollouts, not a newly sampled rollout. Claude and Gemini retain their original session counts. Claude has a proprietary system prompt and high effort; Gemini uses Antigravity high effort. Tool implementations, inference budgets, provider defaults and training exposure differ. These are matched proteins and task prompts, not matched compute or identical full harnesses. The source study allowed memory-based fold recognition; neither it nor this comparison establishes training-data decontamination for general-purpose LLMs.

Mochi, Fable 5.2 and Opus 5.5 have three sessions per protein. Opus 5 has three on 12 proteins and one on eight; each Gemini model has one per protein. Mochi's network prohibition is enforced by Docker. Sergey's source reports no detected network use in Gemini transcripts, while Claude's shell could reach the network and its usage was not audited. This comparison preserves that limitation of the archived baselines.

## Timing and provenance

The run recorded 2,922,278 generated tokens across 1935 completed API responses and 1886 executed tool calls. Median recorded server inference time was 27.7 min; median session wall time was 27.9 min. [data/timings.csv](data/timings.csv) preserves every attempt. `elapsed_seconds` sums the server's first-token plus generation time, from scheduling to the last token. The installed server's `build_per_request_timing_metrics` measures first-token time from scheduling, so queue time is already excluded and is reported separately in `queue_seconds` ([definition audit](data/timing_metric_definition.json)); `api_elapsed_seconds` separately records client request wall time. Server metrics were captured in each raw response during evaluation, and worker metadata was queried during the run. `server_timing_complete` flags whether every request received timing metrics. Token counts and server inference time exclude any generation whose response was lost to a timeout; client wall time still includes those failed requests. Weight loading is zero for reuse of an already-running service; this does not estimate cold-start cost. No timing comparison with Sergey's models is possible because those historical sessions lack timings.

[data/source_manifest.json](data/source_manifest.json) hashes source files and selected inputs. [data/run_audit.json](data/run_audit.json) validates all 60 exact task prompts, tokenization, sampling parameters, seeds, model identities and timing coverage. [data/publication_manifest.json](data/publication_manifest.json) identifies and hashes the public archive containing requests, responses, tool traces, generated files, all attempt outcomes, tokenizer, frozen truths and baseline contact files. Capability URLs and credentials are excluded. This explicitly requested read of 20 eval-test proteins is recorded in exp245's ledger. No W&B run was initialized.

## Reproduction

The committed CSVs are sufficient to regenerate every figure with `uv run python plot.py`; `uv run python build_summary.py` rebuilds the PDF from those figures and the committed narrative. Neither command needs the raw archive or a model server.

Use the experiment's committed `uv.lock`. The public archive unpacks relative to this experiment directory; its SHA256 and anonymous-download verification are in the publication manifest. With it unpacked, `uv run python harvest_outputs.py` collects the generated files without changing any raw outcome, `uv run python audit.py` checks the complete inference record, `uv run python score.py` verifies all archived baselines and scores Mochi, `uv run python plot.py` rebuilds the PNGs, `uv run python write_report.py` regenerates this prose, and `uv run python build_summary.py` rebuilds the PDF from saved plots and narrative. These commands make no model requests.

Alternatively, `prepare.py` rebuilds the frozen inputs using git revision `017a83f68cd940af5cd521e41d61f7977c68b034` (fetch PR #392 if needed). Baseline contacts come from `sokrypton/marinfold-llm-agent-contacts@96d028eef7a242973471fdf2a2db5497b7ff9f4c`. `run_sessions.py` is the explicit inference entry point; it requires an endpoint file, refuses to overwrite sessions and records its own source digest. `publish_to_hf.py --upload` rebuilds and publishes the public archive and verifies an anonymous download.

`uv run python verify_source_scorer.py` repeats the direct cross-check against the original exp389 scoring implementation; it requires the same source git revision to be fetched.

## Conclusion

Mochi-SFT has lower observed mean precision than all five archived general-purpose LLMs on all four headline metrics. This ordering holds for all three Mochi summaries. Requiring a completed agent session, Mochi-SFT scores **0.0317 P@L/5 and 0.0232 P@L/2** against native-only contacts, and **0.0732 / 0.0622** against full ConFind. Averaging available nonempty files within each protein gives **0.0390 / 0.0317 native** and **0.0990 / 0.0895 full**. Claude Fable 5.2's archived scores are 0.3026 / 0.2317 native and 0.4626 / 0.4019 full. The gap persists when averaging the 49 nonempty predictions across all 20 proteins. These measurements apply to the recorded harness and fixed task; they do not establish broad protein-structure accuracy or equal-compute performance. The raw outputs, failure-inclusive analyses and available-file comparison are retained so readers can distinguish contact ranking from session-format and infrastructure failures.
