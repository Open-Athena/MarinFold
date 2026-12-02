# Mixed-GLM-outcome science pilot ($50 hard ceiling)

Follow-up within experiment #383: replace the ceiling-limited MCQs with a frozen,
private cohort of computational tasks, retaining the same 16 frozen respondents.
This is a different task/harness format, not an apples-to-apples MCQ comparison.

## Authorization and scope

User authorized the mixed-outcome subset if spending is under **$50**. Use a
**$45 provider dispatch ceiling**, leaving $5 headroom. Count every unknown POST
at its full frozen worst-case reservation. A shared-key usage delta is an extra
conservative floor. Do not infer that a failed/ambiguous request was free.
No paid request retries, repair calls, completed-answer resampling, regenerated
tasks, or additional cohorts. Stop dispatch at the budget or identity/auth gates;
never silently shrink the panel to claim a completed matrix.

## Cohort gate

The completed source bank has 68 provisionally accepted tasks with 1/3 or 2/3
GLM full-pass outcomes. Freeze **33 tasks × 16 respondents = 528 episodes**, in
seven source-record groups, after excluding explicit non-graded/submission
failures and pre-inspected unresolved/defective cases. Cached native positive
and negative controls must have passed. Match accepted submission digests to the
final validation evidence; do not confuse draft proposals or rejected hardening
versions with final accepted tasks. The exclusion audit is retained privately.

This is a purposively selected cohort conditional on GLM outcomes, not a random
biology sample. Source-record grouping is not independent-study/rights clearance.
No frozen BioTasks held-out set is used. Questions, original IDs, references,
raw API response IDs, credentials, sandbox addresses and arbitrary exceptions
stay private. No independent scientific, rights, eval-overlap or training
clearance is claimed.

## Common evaluation protocol

Three pinned routes do not advertise native function calling. Therefore use one
**common text-shell transport for all 16**, wrapping the native shell harness:
only an entire fenced `bash` block is executed; any other response is submitted
as the original task's final answer. No substring search, parser repair or final
answer rewriting. Preserve the native task, resource bytes and grader exactly.

- Eight model responses maximum per episode.
- 16,384 completion tokens total per episode, including reasoning.
- 32,768 cumulative input-token admission target; UTF-8 size plus framing is a
  conservative local admission guard, not proof of proprietary rendering.
- Temperature 0, top-p 1, provider-default reasoning, pinned route and advertised
  generation/quantization. No route fallback or native-tool emulation service.
- No compaction or shortened prompts. Explicitly retain token/turn exhaustion
  as missing, not a fabricated verifier failure.
- Financial reservations use full advertised context, not the local token guard.
  Usage/cost and request receipts are persisted separately for every POST.
- Strict native full pass plus numeric partial credit are reported separately.
  Grader/infrastructure/transport/format/limit outcomes remain distinguishable.
- All traces are message-mode evaluation evidence with zero training masks;
  no exact-token/logprob or training-trajectory claim.

Model code runs only in native Iris SANDBOX containers, denied all network egress
and given no credential environment. Reference/grader resources are installed
only in a separate verifier. The API credential remains on the operator host.
Never execute generated scripts on that host. Native engine is pinned to Marin
`c3288dc50222ea81d94d730bce1cf14e62d15004`, in a clean beta-owned checkout with its
committed `uv.lock`; gamma's worktrees are read-only.

Before any paid call, replay a scripted shell action and positive/negative
control through the real adapter/engine. Verify the actor cannot see credentials
or grader code and cannot connect to cloud metadata. This preflight makes no
model requests. Separate old preflight directories with no paid intents are
retained; they are not hidden collection restarts.

## Operations

`science_pilot.py` is run from the pinned native environment (not the lightweight
analysis venv). The driver is host-side; only credential-free CPU task/verifier
containers run on Iris. Up to four independent episodes overlap; verifiers are
reset between leases through the native exposed API. A durable owner lock and
per-episode/per-POST intents prohibit accidental replay. Sandbox IDs are recorded
privately, and native cleanup plus a finite TTL bounds orphan exposure.

```bash
# $MARIN_NATIVE is the clean checkout at the exact commit above.
# $SOURCE, $QUOTES, $RUN and $IRIS_CONTROLLER_URL are private operator paths/config.
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_pilot.py prepare --root "$RUN" --source "$SOURCE" --quotes "$QUOTES"
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_pilot.py check --root "$RUN"
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_pilot.py run --root "$RUN" --concurrency 4
```

Code and helpers must hash-match the frozen protocol before paid dispatch.
Never delete an owner lock or rerun an episode to fill a missing cell. Diagnose
and retain the original attempts first; any recovery that makes new paid calls
requires an explicit amendment rather than reusing old identities.

Allowlisted public scalar exports (including incomplete/unattempted cells):

```bash
uv run science_export.py --root "$RUN" --output data/science_mixed_20261202
```

`timings.csv` uses API-request wall time as elapsed inference-facing time, and
full episode wall time as total; remote GPU/weight-load timings are unknown.
`physical_timings.csv` includes each durable POST intent, with null durations for
intents without receipts. Episode timings also include interrupted attempts;
late POST completions are retained in observed API wall-time counters rather
than fabricating a consistent completed-episode duration. No costs are imputed
for missing billing evidence: their reservations remain visible. Budget accounting also
preserves intents whose receipt could not be written.

## Verification

Current base suite: 90 passed, eight native-environment tests skipped. In the
pinned native environment those eight tests pass, including ambiguous POST
non-replay, retained unknown reservation, budget refusal before POST, exact
text-shell roundtrip and final-answer non-repair. Ruff passes; type-check native
entry points with the native interpreter:

```bash
uv run pyrefly check --python-interpreter-path "$MARIN_NATIVE/.venv/bin/python" \
  science_pilot.py science_export.py
```

## Current state: paused after the initial shakedown

The first frozen run (code `71ceed72`, protocol hash
`5495d237f4f277b910b677da678a73b79f00827e94c93d472d76b364f1e1f03d`)
was operator-paused rather than spending further on a low-yield measurement
protocol. It has **66 episode intents, 62 terminal episode records, 174 POST
intents and 170 receipts**. Only **14 episodes have usable strict grades**;
the remaining attempted cases include token/turn limits, final-format failures,
provider errors, interrupted requests and task-interface failures. No aggregate
science-difficulty or IRT conclusion is supported by this subset.

Known API charges are **$0.415236085**, unknown reservations **$0.582466380**,
conservative local bound **$0.997702465**. The remaining 462 logical cells were
never attempted; four interrupted episode intents stay explicitly incomplete.
No paid request or completed answer was replayed. Only owned sandbox IDs were
cancelled, with zero active owned sandboxes confirmed. No collector is active.

Two accepted source tasks lacked the shell capability required by this harness;
that was missed by the original cohort-level interface screen despite the live
canary passing. Those tasks incurred no paid requests. The prospective preparation
gate now rejects them, yielding 31 rather than 33 candidates. Original source
artifacts and the original 33-task frozen protocol are unchanged. Private offline
diagnostic replay is never counted as fresh response evidence or training data.

The common text-shell protocol also produces too much formatting/limit censoring
to call this a qualified difficulty-calibration pass. Do not silently broaden the
command/final parser, raise episode limits, retry failed cells, or merge different
protocols. A continuation requires an explicit frozen amendment, original billing
baseline/reservations and physical identities retained, and a decision about
comparable tool support / episode budget before more paid calls.

Prospective fixes also add graceful stop-signal handling and private exception
cause chains. They do not retroactively change the initial run's policy or labels.
Public allowlisted partial results are in `data/science_mixed_20261202/`.
