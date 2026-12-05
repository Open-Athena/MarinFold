"""Regenerate the experiment's prose and summary slides from saved result tables."""

import json

import pandas as pd

from plot import LABELS, ORDER
from prepare import ROOT, SOURCE_SHA

TITLE = "exp: Mochi-SFT on Sergey's 20-protein sequence-only contact benchmark"


def main() -> None:
    summary = pd.read_csv(ROOT / "data/summary.csv")
    paired = pd.read_csv(ROOT / "data/paired_differences.csv")
    available_paired = pd.read_csv(ROOT / "data/available_paired_differences.csv")
    sessions = pd.read_csv(ROOT / "data/mochi_sessions.csv")
    timings = pd.read_csv(ROOT / "data/timings.csv")
    sensitivity = pd.read_csv(ROOT / "data/sensitivity.csv")
    audit = json.loads((ROOT / "data/run_audit.json").read_text())
    source_validation = json.loads((ROOT / "data/source_scorer_validation.json").read_text())
    collection = json.loads((ROOT / "data/output_collection.json").read_text())
    per_protein = pd.read_csv(ROOT / "data/per_protein.csv")
    table = summary.pivot(index="model", columns="metric", values="mean")
    mochi = table.loc["mochi-sft"]
    available = table.loc["mochi-sft-available"]
    available_proteins = int(((per_protein.model == "mochi-sft-available") & (per_protein.sessions > 0)).sum())
    fable = table.loc["claude-fable-5-2"]
    successful = int((sessions.status == "completed").sum())
    failed = sessions[sessions.status != "completed"]
    saved_count = int((sessions.parsed_pairs > 0).sum())
    recovered_count = sum(r["original_status"] == "missing_contacts" and r["status"] == "completed"
                          for r in collection)
    proxy_timeouts = int(((timings.status == "http_error") & (timings.error_type.astype(str) == "504")).sum())
    context_rejections = int(((timings.status == "http_error") & (timings.error_type.astype(str) == "400")).sum())
    contact_copy_conflicts = sum(len({p["sha256"] for p in r["contacts.txt_candidates"]}) > 1
                                 for r in collection)
    saved = sensitivity[sensitivity.analysis == "saved_files_including_failed_sessions"].set_index("metric")["mean"]
    metrics = ["native_all_L5", "native_all_L2", "full_all_L5", "full_all_L2"]
    llms = [model for model in ORDER if model.startswith(("claude-", "gemini-"))]
    below_all = bool((table.loc[llms, metrics] > available[metrics]).to_numpy().all())
    comparison = ("Mochi-SFT has lower observed mean precision than all five archived general-purpose LLMs "
                  "on all four headline metrics. This ordering holds for all three Mochi summaries."
                  if below_all else "The three Mochi summaries and archived references are compared below.")
    rows = ["| Model | Native P@L/5 | Native P@L/2 | Full P@L/5 | Full P@L/2 |",
            "|---|---:|---:|---:|---:|"]
    for model in ORDER:
        rows.append("| " + LABELS[model] + " | " + " | ".join(f"{table.loc[model, m]:.4f}" for m in metrics) + " |")
    headline = (f"Requiring a completed agent session, Mochi-SFT scores **{mochi.native_all_L5:.4f} P@L/5 and {mochi.native_all_L2:.4f} P@L/2** "
                f"against native-only contacts, and **{mochi.full_all_L5:.4f} / {mochi.full_all_L2:.4f}** against full ConFind. "
                f"Averaging available nonempty files within each protein gives **{available.native_all_L5:.4f} / {available.native_all_L2:.4f} native** "
                f"and **{available.full_all_L5:.4f} / {available.full_all_L2:.4f} full**. "
                f"Claude Fable 5.2's archived scores are {fable.native_all_L5:.4f} / {fable.native_all_L2:.4f} native "
                f"and {fable.full_all_L5:.4f} / {fable.full_all_L2:.4f} full.")
    deltas = []
    for label, frame in (("Completion required", paired), ("Available files", available_paired)):
        for metric in metrics:
            row = frame[(frame.reference == "claude-fable-5-2") & (frame.metric == metric)].iloc[0]
            deltas.append(f"| {label} | {metric} | {100 * row.mochi_minus_reference:+.2f} | "
                          f"[{100 * row.ci_low:+.2f}, {100 * row.ci_high:+.2f}] | {row.wins}/20 |")
    failure_rows = "\n".join(f"| {status} | {count} |" for status, count in failed.status.value_counts().items())
    variants = pd.read_csv(ROOT / "data/prompt_variant_per_protein.csv")
    variant_rows = []
    for (prompt, model), group in variants.groupby(["prompt", "model"]):
        if prompt in {"auto1", "simple"} and len(group) == 20:
            variant_rows.append("| " + f"{prompt} / {LABELS.get(model, model)}" + " | " +
                                " | ".join(f"{group[m].mean():.4f}" for m in metrics) + " |")
    primary_vs_saved = " | ".join(f"{saved[m]:.4f}" for m in metrics)
    available_values = " | ".join(f"{available[m]:.4f}" for m in metrics)
    protocols = "[data/protocol.json](data/protocol.json)"
    text = f"""---
marinfold_experiment:
  issue: 393
  title: '{TITLE.replace("'", "''")}'
  kind: evals
  branch: exp393/mochi-sft-contacts
---

# {TITLE}

[Issue #393](https://github.com/Open-Athena/MarinFold/issues/393) · [Summary PDF](plots/summary.pdf) · [Public raw artifacts](https://huggingface.co/buckets/open-athena/MarinFold/tree/data/exp393-mochi-sft-sequence-contacts) · Updated 2026-12-05

**{comparison}**

{headline}

The experiment ran exactly 60 Mochi sessions (three per protein): **{successful}/60 finished normally with contact files**, and **{saved_count}/60 saved at least one parseable pair**. Failed sessions count as zero in the primary results. No Claude, Gemini or MarinFold inference was rerun. This is the exact 20-protein, anonymous-sequence `var_core` task from Sergey's [PR #392](https://github.com/Open-Athena/MarinFold/pull/392), frozen at `{SOURCE_SHA}`.

## Question and hypothesis

How well does production Mochi-SFT predict sequence-only contacts compared with Sergey's existing Claude and Gemini agents under the same task prompt? The preregistered expectation was that Mochi could recover some contacts through reasoning and Python but might trail the strongest Claude agent and the archived MarinFold predictions. The checkpoint, targets, prompt, repeat count and generation limits were fixed before test scoring; no prompt or model selection used these results.

## Results

All-range contacts have sequence separation at least six. Entries average sessions within each protein, then give all 20 proteins equal weight. The two contact definitions are separate outcomes and must not be pooled.

{chr(10).join(rows)}

![Model comparison](plots/model_comparison.png)

Mochi minus Claude Fable 5.2, in percentage points; 95% intervals use 20,000 paired protein-bootstrap draws (seed 393):

| Analysis | Metric | Difference (pp) | 95% interval (pp) | Mochi wins |
|---|---|---:|---:|---:|
{chr(10).join(deltas)}

![Paired differences](plots/paired_differences.png)

[data/per_protein.csv](data/per_protein.csv) contains every model/protein result. [data/summary.csv](data/summary.csv) and [data/paired_differences.csv](data/paired_differences.csv) include both all-range and long-range (separation at least 24) metrics at L/5, L/2 and L. Intervals measure variation across this set of proteins; they do not account for unequal repeat counts or all stochastic session uncertainty.

![Per-protein scores](plots/per_protein.png)

### Failures and format sensitivity

| Recorded failure | Attempts |
|---|---:|
{failure_rows}

The HTTP failures comprise {proxy_timeouts} proxy timeouts (504) and {context_rejections} context-limit rejection (400). The latter occurred on `8v6t_A` run 0: 233,983 input tokens plus 30,553 requested output tokens exceeded the server's 262,144-token context. The frozen runner did not clamp its output request to the remaining context. These are harness limitations, and the affected attempts were preserved without retry.

All failed attempts remain in the denominator, including attempts that left a contact file before a later error. A normal final message with an empty or unparseable contact file is also a failure and scores zero. The primary result is therefore an end-to-end session score. No failed evaluation session was regenerated or selected using its score. [data/mochi_sessions.csv](data/mochi_sessions.csv) records status, parsed-pair count, unique valid-pair count and script availability for all 60 attempts.

As a post-hoc diagnostic requiring no new inference, scoring every saved nonempty contact file, including files from failed sessions, gives:

| Analysis | Native P@L/5 | Native P@L/2 | Full P@L/5 | Full P@L/2 |
|---|---:|---:|---:|---:|
| Saved contact files, failed sessions included | {primary_vs_saved} |
| Available nonempty files per protein | {available_values} |

The available-file row follows the source study's averaging of scorable files: average every nonempty saved prediction within each protein, then weight all 20 proteins equally. **{available_proteins}/20 proteins have at least one such file**, from {saved_count}/60 attempts; an uncovered protein would still receive zero. This additional diagnostic was specified before contact accuracy was inspected, after checking the source's failure filtering. It conditions on file availability and can be optimistic if missing files are associated with difficult sessions. The preregistered primary and the saved-files /60 row retain the failure penalty. [data/available_paired_differences.csv](data/available_paired_differences.csv) contains the corresponding paired comparisons.

Output files are collected recursively by the requested anonymous basename. The source harness takes the first recursive glob match; this collector instead preserves the prompt's explicit output path when it exists, as the original Mochi runner did. There are {contact_copy_conflicts} sessions with differing contact-file copies. If the requested path is absent, conflicting copies fail collection. This rule was set before scoring after finding two different script copies. Every candidate path and hash is recorded, and no choice depends on accuracy. This recovered {recovered_count} normal finishes that the initial runner had marked as missing contacts. Original outcomes and a separate hashed collection record are preserved; directory-placement recovery makes no model calls. The saved-contact analysis uses all {saved_count} nonempty files and assigns zero to the remaining attempts, still averaging all three attempts for each protein. It does not condition on successful sessions.

The primary scorer exactly reproduces exp389: unlisted resolved pairs tie at zero, so a short list can receive accidental credit from the stable tie order. [data/sensitivity.csv](data/sensitivity.csv) also reports a stricter diagnostic that counts unlisted pairs as wrong; it leaves all four headline primary scores unchanged. Every nonempty Mochi file contains the requested number of ranked lines. Neither diagnostic replaces the preregistered primary result.

### Sergey's prompt variants (context only)

The separate exp391 study uses different prompts. Its archived `auto1` and `simple` results are included for context; Mochi was only evaluated on `var_core`.

| Prompt / model | Native P@L/5 | Native P@L/2 | Full P@L/5 | Full P@L/2 |
|---|---:|---:|---:|---:|
{chr(10).join(variant_rows)}

## Exact task and execution

The target manifest contains the same 20 test sequences, lengths (100–300 residues), anonymous IDs (`protein_` plus the first six characters of SHA1(target)) and requested pair count `round(1.9 L)` as exp389. The `var_core` template and saved user messages are byte-identical to the source after its original ID, sequence and N substitutions. Mochi's pinned native chat template removes the single trailing newline during serialization; the task text is otherwise unchanged. The four orphan proteins and every other eval-test protein are excluded. The model is not supplied with PDB accessions, ground truth, MSA information or this repository.

Mochi-SFT is the 535B-A23B production export `hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1`, served as `hero-sft-step400407` by the existing `/rav/hero-sft-step400407-bf16-b` job. The model identity was checked before every session. The tokenizer and native chat template are `marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`. Marin source reference: `14836af7a52c3dd8ed96215b5c123bb09cf918ad`. Server runtime and observed GB200 hardware are recorded in [data/server_metadata.json](data/server_metadata.json); no server restart, new GPU allocation or model-weight transfer was needed.

The shared server has no automatic tool parser. Requests therefore use `/v1/completions`, applying the pinned native template locally with thinking enabled and passing token IDs with **exactly one BOS**. Native Hermes tool calls are parsed locally and executed inside a dedicated Docker container with Python 3.12 and NumPy 2.2.6, no network, a read-only root filesystem and only its empty work directory mounted. Bash, Read and Write capabilities match the task's needs; all reasoning is retained between turns. The exact system prompt, tool schemas, image hash and generation configuration are in {protocols}.

Each session permits 64 turns, at most 65,536 generated tokens per turn and 131,072 generated tokens total; temperature 1.0, top-p 0.95, top-k disabled. Seeds are `393000 + 100*target_index + run + turn`. The client timeout is configured to two hours per call and tool timeout to 120 seconds. The shared proxy additionally enforces a 600-second upstream response deadline; {proxy_timeouts} attempts ended with HTTP 504 from that deadline and were retained without retry. The run began with ten concurrent sessions. Six additional clients later claimed unstarted sessions in reverse order; a final group of twelve clients claimed the remaining unstarted attempts. These scheduling changes increased concurrency to at most 28 on the existing server. Atomic session-directory creation prevents duplicate inference; model, prompts, seeds and budgets stayed fixed. Both dispatch records are preserved in [data/additional_dispatch.json](data/additional_dispatch.json) and [data/final_dispatch.json](data/final_dispatch.json). Three implementation smoke attempts used only a synthetic file-write task: the first detected missing server tool parsing, the second detected a missing local Jinja dependency, and the third passed. All are archived; none used a protein or contributed a score.

## Scoring and comparability

Ground truth is frozen from exp389: native-only labels are exp245's original file, and full labels are Sergey's full-ConFind file. Native-only uses the actual residue side chains; full ConFind considers substitutable amino acids and rotamers at each backbone position, making it a different and more permissive contact definition. Contacts require degree at least 0.001; candidates include only pairs of resolved residues. Budgets use the full input sequence length, floor(L/5) and floor(L/2), clamped to the available candidate count. Ranked contact-file order determines scores, duplicate pairs retain their first rank, and unlisted pairs have score zero with stable mergesort ties. Predicted numeric confidence values are not used to reorder the file.

The independent scorer reproduces **all 2,448 precision values from all 204 archived test sessions exactly at their published four-decimal precision**. A direct cross-check using Sergey's original pinned scorer also reproduces **all {source_validation['precision_values_checked']} precision values from Mochi's {source_validation['nonempty_files']} nonempty files with zero difference at full precision**, recorded in [data/source_scorer_validation.json](data/source_scorer_validation.json). The 100-rollout MarinFold reference is reused from Sergey's table; its single-rollout row is the mean of 100 separate rollouts, not a newly sampled rollout. Claude and Gemini retain their original session counts. Claude has a proprietary system prompt and high effort; Gemini uses Antigravity high effort. Tool implementations, inference budgets, provider defaults and training exposure differ. These are matched proteins and task prompts, not matched compute or identical full harnesses. The source study allowed memory-based fold recognition; neither it nor this comparison establishes training-data decontamination for general-purpose LLMs.

Mochi, Fable 5.2 and Opus 5.5 have three sessions per protein. Opus 5 has three on 12 proteins and one on eight; each Gemini model has one per protein. Mochi's network prohibition is enforced by Docker. Sergey's source reports no detected network use in Gemini transcripts, while Claude's shell could reach the network and its usage was not audited. This comparison preserves that limitation of the archived baselines.

## Timing and provenance

The run recorded {int(timings.completion_tokens.sum()):,} generated tokens across {audit['responses']} completed API responses and {audit['tool_calls']} executed tool calls. Median recorded server inference time was {timings.elapsed_seconds.median() / 60:.1f} min; median session wall time was {timings.total_seconds.median() / 60:.1f} min. [data/timings.csv](data/timings.csv) preserves every attempt. `elapsed_seconds` sums the server's first-token plus generation time, from scheduling to the last token. The installed server's `build_per_request_timing_metrics` measures first-token time from scheduling, so queue time is already excluded and is reported separately in `queue_seconds` ([definition audit](data/timing_metric_definition.json)); `api_elapsed_seconds` separately records client request wall time. Server metrics were captured in each raw response during evaluation, and worker metadata was queried during the run. `server_timing_complete` flags whether every request received timing metrics. Token counts and server inference time exclude any generation whose response was lost to a timeout; client wall time still includes those failed requests. Weight loading is zero for reuse of an already-running service; this does not estimate cold-start cost. No timing comparison with Sergey's models is possible because those historical sessions lack timings.

[data/source_manifest.json](data/source_manifest.json) hashes source files and selected inputs. [data/run_audit.json](data/run_audit.json) validates all 60 exact task prompts, tokenization, sampling parameters, seeds, model identities and timing coverage. [data/publication_manifest.json](data/publication_manifest.json) identifies and hashes the public archive containing requests, responses, tool traces, generated files, all attempt outcomes, tokenizer, frozen truths and baseline contact files. Capability URLs and credentials are excluded. This explicitly requested read of 20 eval-test proteins is recorded in exp245's ledger. No W&B run was initialized.

## Reproduction

The committed CSVs are sufficient to regenerate every figure with `uv run python plot.py`; `uv run python build_summary.py` rebuilds the PDF from those figures and the committed narrative. Neither command needs the raw archive or a model server.

Use the experiment's committed `uv.lock`. The public archive unpacks relative to this experiment directory; its SHA256 and anonymous-download verification are in the publication manifest. With it unpacked, `uv run python harvest_outputs.py` collects the generated files without changing any raw outcome, `uv run python audit.py` checks the complete inference record, `uv run python score.py` verifies all archived baselines and scores Mochi, `uv run python plot.py` rebuilds the PNGs, `uv run python write_report.py` regenerates this prose, and `uv run python build_summary.py` rebuilds the PDF from saved plots and narrative. These commands make no model requests.

Alternatively, `prepare.py` rebuilds the frozen inputs using git revision `{SOURCE_SHA}` (fetch PR #392 if needed). Baseline contacts come from `sokrypton/marinfold-llm-agent-contacts@96d028eef7a242973471fdf2a2db5497b7ff9f4c`. `run_sessions.py` is the explicit inference entry point; it requires an endpoint file, refuses to overwrite sessions and records its own source digest. `publish_to_hf.py --upload` rebuilds and publishes the public archive and verifies an anonymous download.

`uv run python verify_source_scorer.py` repeats the direct cross-check against the original exp389 scoring implementation; it requires the same source git revision to be fetched.

## Conclusion

{comparison} {headline} The gap persists when averaging the 49 nonempty predictions across all 20 proteins. These measurements apply to the recorded harness and fixed task; they do not establish broad protein-structure accuracy or equal-compute performance. The raw outputs, failure-inclusive analyses and available-file comparison are retained so readers can distinguish contact ranking from session-format and infrastructure failures.
"""
    (ROOT / "README.md").write_text(text)
    narrative = f"""## Mochi-SFT: the matched 20-protein experiment

Exact var_core task and anonymous sequences from Sergey's PR #392. Three independent Mochi sessions per protein. No other model was rerun.

{comparison}

{headline.replace('**', '')}

## What the comparison controls

Same task prompt, amino-acid sequences, requested pairs and two frozen ConFind truths. P@L/5 and P@L/2 use full sequence length and resolved candidates.

Python and file tools are available in isolated networkless containers. The task allows recalled fold knowledge. Provider system prompts, agent harnesses and compute budgets differ.

## Completion and uncertainty

{successful}/60 sessions completed. {saved_count}/60 saved nonempty predictions, covering all {available_proteins}/20 proteins. Failed sessions count as zero in the primary analysis. Saved-file sensitivity, including failed sessions: native P@L/5 {saved.native_all_L5:.4f}, P@L/2 {saved.native_all_L2:.4f}; full {saved.full_all_L5:.4f} and {saved.full_all_L2:.4f}.

Means weight all 20 proteins equally after averaging repeats. Intervals use 20,000 paired protein-bootstrap samples; they do not capture all session variability.

## Validation and reproducibility

All 2,448 precision scores from 204 archived baseline sessions reproduce exactly to published precision. Every Mochi prompt, tokenized request, seed and advertised checkpoint identity was audited.

The original exp389 scorer reproduces all {source_validation['precision_values_checked']} precision values from the {saved_count} nonempty Mochi files exactly at full precision.

CSV inputs, figure scripts, raw requests/responses, tool transcripts, generated files and timings are preserved. Regenerate the analysis without model inference. Experiment issue #393 remains open for human review.
"""
    (ROOT / "summary_narrative.md").write_text(narrative)
    print("Regenerated README and summary narrative.")


if __name__ == "__main__":
    main()
