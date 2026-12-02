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

No scientific/reference/rights/training clearance, production qualification,
future paid study, automatic rerun or merge is granted by this amendment.
