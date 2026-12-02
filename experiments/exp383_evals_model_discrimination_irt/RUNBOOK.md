# Runbook

Run commands from this experiment directory. `uv sync --group dev` installs the
locked lightweight environment. Keep `$PRIVATE_ROOT` on private durable storage,
with mode 0700, outside tracked directories. Never paste keys into command logs,
GitHub, chat or source code. Source an approved private credential file or inject
`OPENROUTER_API_KEY` through the process environment.

## Preparation (no paid calls)

Obtain gamma's private provisional v3 `manifest.json`, `taskspecs.jsonl`, and
`option-mappings.jsonl` from their approved archive into `$PRIVATE_ROOT/source`.
`prepare.py` checks all three hard-coded hashes; do not substitute another bank
or the BioTasks held-out set. Private artifact locations are deliberately not
included in public configuration.

```bash
uv sync --group dev
uv run quote.py --output "$PRIVATE_ROOT/quotes"
uv run prepare.py --source-dir "$PRIVATE_ROOT/source" \
  --prices panel_selection.json --endpoint-dir "$PRIVATE_ROOT/quotes" \
  --output "$PRIVATE_ROOT/campaign" --count 300 --seed 383
uv run pytest -q
uv run ruff check .
uv run pyrefly check
```

The quote command reads public metadata only. It fails if selected provider
prices/capabilities differ. Use a fresh quote directory rather than overwrite
an immutable snapshot. Investigate/review a changed quote before freezing a new
protocol; do not silently choose another provider. Endpoint names/model IDs and
quantization are recorded in the resulting protocol.

`cohort.json` contains private prompts, reference keys and original IDs. Do not
copy it into git or public storage. `protocol.json` contains an explicit metadata
allowlist suitable for review/publication. Once any physical intent exists,
do not create a new campaign directory to bypass its ledger or change its code
fingerprint. The preserved experiment code must match the frozen protocol.

## Authorized bounded-retry continuation (current entry point)

The user authorized retries after the initial partial run. Policy history records
the 429-only policy followed by explicit transient 5xx handling.
Use the SAME original campaign root; do not reset its ledger, metadata or receipts.

```bash
uv run retry_collect.py --campaign "$PRIVATE_ROOT/campaign" --concurrency 8
```

This creates `retry_policy.json` and an attempt-indexed `retry_ledger.sqlite3`,
importing all original attempts, actual costs, unknown-charge reserves and the
original billing baseline. Original receipts and the original SQLite ledger
stay byte-for-byte unchanged. Every new POST has its own reserved/fsynced intent
and receipt directory. Maximum eight attempts per cell; only explicit HTTP429
responses qualify under the initial policy. The recorded amendment also permits
explicit 5xx error replies with no completion choices, after a 521 gateway failure.
Backoff uses jittered 1/2/4/8-second ceilings (never more than
8 seconds), with a shared dispatch cooldown to avoid hammering the same account.
A due retry takes priority over fresh cells. Exhausted cells remain missing;
Isolated ambiguous/invalid outcomes stay missing with reservations held while
other cells continue. Identity, request/config, auth, funding and budget failures
still stop dispatch. Successful, wrong,
malformed and truncated answers are not resampled.

Resume this entry point, NOT `collect.py`, once the retry ledger exists. A result
saved before ledger completion is reconciled without another POST. An intent
without a response stays ambiguous and is not retried. `retry_state.json` reports
both physical attempts and logical pairs. The final `retry_export_pointer.json`
points to an immutable selected-outcome view and separate numeric exports; the
physical-attempt audit includes every failure and retry. Selected response costs
alone are not the full campaign bill; use all-attempt accounting/reservations.
The $80 dispatch bound includes original work and every retry.

## Original one-pass collector (historical; do not relaunch after retry migration)

An authorized key must permit inference and read-only `/key` billing queries,
with a finite `limit_remaining`. Account-wide `/credits` access is management-only
and is neither requested nor required. The key allowance does not establish
account-wide funding; an upstream insufficient-credit rejection stops dispatch.
There is no credential embedded in this project or fallback to unrelated keys.

```bash
uv run collect.py --campaign "$PRIVATE_ROOT/campaign" \
  --export "$PRIVATE_ROOT/export" --concurrency 8
```

Monitor the emitted scalar accounting/status counters and private `state.json`.
A nonzero exit is not authorization for another physical attempt. First inspect
its fixed stop class, per-pair intents and immutable private receipts. A safe
resume with the same root/code/protocol skips every previous intent, including
unknown POST outcomes. It reconciles an existing result saved immediately before
a crash without replaying that request. It does not automatically resolve
unknown provider charges; those reservations remain held, and a missing-cost
stop requires operator review. Never delete an intent, overwrite a response,
change an unknown to zero, or copy the protocol to a new root to rerun pairs.
No provider stop/repair/cancellation API is used by this collector.

The client has no retries. It stops new dispatch after an infrastructure,
route/identity or missing-cost failure and lets already-submitted calls finish.
A billing/credit read failure is also a stop, not permission to disable the
budget gate. The upper reservation can cause early stopping even if actual
charges are lower. Completion of the entire 4,800-pair plan is conditional on
funding and actual consumption; respecting the budget takes precedence.

The private folder contains raw API JSON, normalized receipts, timing sidecars,
SQLite intent/accounting state and an owner lock. Back it up privately after a
terminal run; do not snapshot a live SQLite file or publish raw receipts.
Raw reasoning and provider response IDs stay private. No W&B run is initialized
by these scripts; if logging is added, the project's history-file policy applies.

`responses.csv`, `items.csv`, `collection_summary.json` and `accounting.json` are
counter/ordinal exports, not private source snapshots. Review them before copying
into `data/` or a public artifact store. Remote GPU/model-load fields are blank
because unavailable, not zero. The CSV's request latency is not pure model GPU
compute time. Missing final-write timing remains missing after a crash.

## Analyze without any further model calls

```bash
uv run analyze.py --responses "$PRIVATE_ROOT/export" \
  --output data/repeated --scheme repeated --replicates 30 --seed 383
uv run analyze.py --responses "$PRIVATE_ROOT/export" \
  --output data/bootstrap --scheme bootstrap --replicates 100 --seed 383
uv run analyze.py --responses "$PRIVATE_ROOT/export" \
  --output data/jackknife --scheme jackknife --seed 383
uv run analyze.py --responses "$PRIVATE_ROOT/export" \
  --output data/format_zero_sensitivity --scheme repeated --replicates 30 \
  --seed 383 --include-format-zeros
```

Analysis refuses an entirely unobserved calibration respondent rather than
silently pretending its prior is a learned instrument. An unavailable route may
therefore block comparison; report it and obtain an explicit decision before
changing the reference panel. Unattempted/unknown cells remain NaN internally.

Interpret the `common_full_*` columns as shared evaluation references. The
ordinary `spearman`/`kendall_tau_b` columns use each method's own conditional
full-panel reference, useful for within-method probe convergence, not an
independent contest between different definitions of difficulty. Compare common
references and unprobed-response Brier/log loss for the method comparison.
`*_complete_*` rank columns restrict the reference to complete panels; reference
coverage counts accompany all rows. The raw-fraction baseline uses exactly the
same selected probes. Prospective costs use calibration-bank averages only;
recorded test-probe cost is a reporting field, never a selection input.

Summarize distributions and paired replicate deltas before claiming a benefit.
Repeated splits share the same underlying observations. Bootstrap rows mix bank
and split variability; jackknife rows are source-deletion sensitivity. Neither
resampling scheme produces independent respondent repeats or certifies coverage
of a confidence interval. Full-panel references are fitted estimates, not truth.

### Explicit post-hoc wrapper parsing

Finalize only after the collector is terminal (the finalizer requires its lock):

```bash
uv run finalize_retry.py --campaign "$PRIVATE_ROOT/campaign" --output data/final
```

This exports strict and separately labeled normalized logical outcomes, all
physical-attempt timings, and retry-inclusive accounting. Raw receipts/keys stay
private. A stale final marker from an earlier stopped process is rejected.

If inspecting the separately labeled parsing sensitivity (not silently replacing
primary scores), normalize the completed strict export offline:

```bash
uv run normalize.py --campaign "$PRIVATE_ROOT/campaign" \
  --original "$PRIVATE_ROOT/export" --output "$PRIVATE_ROOT/explicit_choice"
uv run analyze.py --responses "$PRIVATE_ROOT/explicit_choice" \
  --output data/posthoc_explicit_choice/repeated --scheme repeated --replicates 30
```

The normalizer accepts only whole fenced JSON or whole bare letters. It preserves
the strict status in an extra column and records its own code/input hashes and
post-hoc status. Raw receipts and the original strict export are not modified.
No ambiguous free-form answer extraction or model-call repair is performed.

## Initial minimal-output / uncertainty experiment

See [PROBE_EFFICIENCY.md](PROBE_EFFICIENCY.md) for estimands, tolerances and
limitations. This phase reuses existing anonymous outputs; no provider credential
or paid call is needed. Both initial plug-in/Laplace runs are already saved under
`data/probe_efficiency_{plugin,laplace}_v1/`, including explicit full-bank model
and item parameter fits, fixed panel membership and all prefix/error curves.

Use a new output directory when rerunning; do not overwrite an analysis protocol.
The documented commands compare every attempted-output budget 0–16, five grouped
90/10 splits, 500 known-truth simulations per regime, and rank/probability stopping
rules. Simulation coverage is conditional on its stated generating regime, not
empirical validation of real task difficulty. Reference containment is not truth
coverage. Reporting can be regenerated without rerunning fits:

```bash
uv run probe_efficiency_report.py --results data/probe_efficiency_laplace_v1 \
  --plot plots/probe_efficiency_laplace_v1.png
```

## Slides

Update `summary_narrative.md`, then render the living summary without rerunning
collection or analysis:

```bash
uv run build_summary.py
```

## Current handoff

The prepared private campaign path and exact launch command are in the matching
beta workspace's gitignored `scratch/exp383/operator_state.json`. Public
`data/readiness.json` records the latest public status snapshot. The credential
was found privately. The completed run has 4,800 logical cells, 5,032 physical
attempts and 232 authorized retries. No collector remains active. Known charges
are $1.606229741; the conservative total bound is $5.781364461. Final strict and
post-hoc exports, all physical timings and policy history are in
`data/final_20261201/`; grouped analyses are in `data/analysis_*`.
Private native receipts/SQLite state are archived and hash verified, with their
location in private operator state. No more model calls are scheduled or
implicitly authorized. Do not launch either collector, delete reservations, or
create another campaign root to fill missing cells.
