# Routing-qualified tool run (v4)

This is the final routing amendment to [v3](SCIENCE_TOOLS_V3.md), under the user's
same instruction to fix the harness and finish within $50 total. Preserve v3's
verified solver workspace, explicit submission channels, 31-task/16-route cohort,
native engine pin, execution limits, isolation and accounting. No task inputs,
reference answers or grader tolerances change.

The pinned Llama-70B route rejected `tool_choice=required` with an explicit routing
404 despite advertising the parameter. No completion choices were returned. The
v3 first wave stopped at seven terminal records; no further matrix was dispatched.
All owned v3 sandboxes are terminal. Prior qualifications together retain
**$0.716118428 known + $0.745569100 held = $1.461687528 local exposure**. The
original shared-key usage floor and baseline also survive.

Use standard **`tool_choice=auto`** consistently on native routes, with the same
shell and submit_answer schemas. This is not a provider fallback or a different
model/quantization. The runtime instruction explicitly requests submit_answer.
An explicit single final JSON fence is a submission channel on either transport;
no arbitrary search, repaired values or task-specific output/reference schema.

## API capability probes before private task dispatch

Frozen `probe` mode makes one public synthetic submission request on each native
route. Probes share the study ledger and use the actual tool schema and routing
parameters. They are NOT task observations or independent biology solves. Their
receipts/costs remain visible and budgeted. Each has its own durable intent and
cannot be replayed. An HTTP 200 confirms API acceptance; an explicit upstream
shared-pool 429 confirms routing reached that provider but remains unavailable,
with its unknown-cost reservation retained. Other rejection/auth/routing failures
stop dispatch. No automatic request retries.

The first real task/model wave then retains the v3 delivery-only gate, including
at least 12 usable grades, never a correctness threshold. It is part of the final
496-episode matrix. The $45 dispatch gate includes ALL qualifications and probes,
leaving $5 below the total study ceiling. Snapshots of parent ledgers are imported
exactly once, regardless of nested negative-ID carry rows. Prior observations
remain separate and immutable; no score pooling across harness versions.

```bash
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_run.py prepare --root "$RUN" --source "$SOURCE" --quotes "$QUOTES" --parent "$PARENT"
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_run.py check --root "$RUN"
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_run.py probe --root "$RUN"
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_run.py run --root "$RUN" --concurrency 4
```

Paid capability-probe ordinals are outside the task cohort and marked separately
in public physical timing records. Their costs are included, not mistaken for
matrix coverage. Raw question/reference content, original IDs, provider IDs,
credentials, controller details and arbitrary exceptions remain private.

## Controller-outage continuation

The shared controller briefly refused an exec connection after 192 terminal
records. The native tool result was unknown; that episode and other stopped
in-flight cases remain missing and are NOT retried. All 286 owned sandbox IDs
were verified terminal after the controller was reachable again. No shared
controller, IAM, worker fleet or unrelated workload was modified.

`science_continue.py` imports the hash-verified frozen transport, limits, workspace,
submission logic and original ledger unchanged. It excludes **every existing
episode intent**, including ambiguous/incomplete ones, and schedules only the
304 never-started cells. It uses an independent exclusive owner/audit record
under `continuations/`, retains the original final/owner records, and never
resets charges or the key-usage baseline. This is scheduler recovery, not a new
harness profile, model draw for an attempted cell, or a missing-cell refill.

```bash
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_continue.py --root "$RUN" --name resume-1 --reason controller_recovered --concurrency 4
```

A second conservative stop at 216 records was diagnosed as an HTTP-200 envelope
containing an upstream 504 timeout error with no choices/model/provider. It is
missing identity evidence, not demonstrated provider/model drift. The original
cell stays missing; after verifying owned cleanup and frozen route metadata,
`resume-2 --reason upstream_error_envelope_reviewed` schedules only 280 untouched
cells. The response and original guard label remain in the audit; no core model,
harness, limits, budget or past score changes.

No scientific/reference/rights/training clearance, production qualification,
future paid study, automatic rerun or merge is granted by this amendment.
