# Tool-capable science run: explicit v2 amendment

The user authorized fixing the harness and then finishing the new run under the
same **$50 total study ceiling**. This supersedes the paused shakedown's tool
protocol, not its evidence or billing. Keep the shakedown as a separate
qualification study; do not combine its scores with the amended matrix.

## Frozen scope and finance

- **31 tasks × the same 16 pinned respondent routes = 496 fresh episodes**.
  These are the previously reviewed mixed-GLM-outcome tasks after rejecting the
  two source records missing the required shell capability. No task generation,
  held-out BioTasks access or difficulty-based filtering of new responses.
- A fresh, versioned matrix under one amended protocol is explicitly authorized
  by the user's instruction to fix the harness and finish. Prior responses are
  not overwritten/relabelled or called independent repeated evidence.
- **$45 provider dispatch guard**, including all prior charges and unknown-cost
  reservations; $5 headroom below the $50 study ceiling. The prior ledger is
  snapshotted read-only and imported as separate negative-ID exposure rows.
  Original key fingerprint, original usage baseline and maximum observed shared
  usage delta survive. Never reset the budget at the new run boundary.
- Carry-in: $0.415236085 known, $0.582466380 unknown reservations, conservative
  exposure $0.997702465. No unknown POST is assumed free.
- No automatic paid request retries, completed-answer resampling or answer repair
  within the amended run. A provider/transport/format/limit failure remains
  distinguishable missing evidence, not a verifier zero.

## Tool-loop changes

**13 routes use native function calling.** Send the native shell function schema,
retain assistant tool-call IDs, arguments, tool observations and any required
provider reasoning linkage across requests. A null content field accompanying a
native tool call is valid. Length-limited calls are not executed.

**Three routes use an explicit text adapter:** Gemma-3-4B, Llama-3.1-8B and
Qwen3.5-35B-A3B on their frozen provider routes. They do not advertise native tool
calling. The adapter supports prose around commands and multiple closed
bash/sh/shell/python/python3 fences. Blocks execute in order in ONE shell call;
Python goes through `python3`, shell working-directory changes persist between
blocks, and the first failure stops later blocks. Mixed final-JSON/executable
fences or nested fences are ambiguous and rejected. Final answers remain
unmodified, including invalid/fenced JSON: no grading/parser repair.

This is the same action capability with a declared per-respondent representation,
not identical wire bytes. Difficulty/IRT parameters are conditional on that
respondent-plus-harness configuration. It is not an isolated comparison of model
knowledge or a claim that the transports are statistically equivalent.

Both transports explicitly tell the model:

- the shell is real and files persist;
- use the task working directory and inspect paths instead of guessing;
- Python standard library is guaranteed; pandas/numpy/scipy/R/jq/bc and package
  installation are NOT available;
- network egress is denied; do not try to pip-install dependencies;
- compute with the supplied data and preserve input files;
- give the original task's requested final JSON, without unnecessary Markdown.

Native tasks, worker data and graders are unchanged. No reference is exposed to
an actor and no model-generated code runs on the credential-bearing host. The
existing pinned native engine at `c3288dc50222ea81d94d730bce1cf14e62d15004` is
used from the beta-owned worktree; gamma worktrees remain read-only. Tool calls
run in credential-free, denied-egress Iris SANDBOX containers. No production
GRPO/exact-token/logprob qualification is implied; all traces are eval-only.

## Limits and lifecycle

- 16 responses, 8,192 completion tokens per response, 16,384 completion tokens
  total including reasoning, 131,072 cumulative input-token admission target.
- No prompt shortening or compaction. The local UTF-8/framing guard is NOT proof
  of proprietary tokenization. Financial reservation still uses the full
  provider-advertised context, maximum frozen input/cache-write price, output
  allowance and request fees before each physical POST.
- Async HTTP requests have a 240-second total deadline inside a longer native
  model-turn deadline. Cancellation writes an uncertain receipt and keeps its
  reservation; no orphaned synchronous POST thread can keep running silently
  after its episode is classified terminal.
- Native startup/tool/verifier/cleanup deadlines and finite sandbox TTL remain
  explicit. Graceful stop signals prevent new admissions while admitted work
  is accounted for and native cleanup finishes. Never cancel another owner's
  sandbox; exact owned job IDs are recorded privately.

## Qualification before paid calls

1. Static native lowering and shell binding validation for **every task**.
2. Replay each task's frozen positive and negative control in real task/verifier
   sandboxes. Require the original expected grade bands; do not adjust tolerances.
3. Exercise native and text tool messages through a live sandbox: prose, multiple
   code blocks, Python, ordered execution, persistent working-directory state,
   final grading, and secret/grader isolation with metadata-network denial.
4. Unit tests cover final-answer non-rewriting, malformed/ambiguous calls,
   preserved native conversation/reasoning linkage, async cancellation with an
   unknown reservation, and idempotent carry-in accounting.

Qualification uses scripted controls, not provider inference or new solves.
It does not independently validate scientific content, lineage, rights or
reference correctness; these remain separate pending gates.

The first paid wave is one **preselected task per route**, retained in the final
matrix—not an extra repeat. Pause for any unexpected infrastructure/contract
failure, or four tool-protocol failures. Provider errors remain missing. No gate
uses whether a task answer is correct, and no task/model is replaced on failure.
Only after that gate passes are the remaining cells dispatched.

## Reproduction and audit

`science_run.py` runs in the pinned native environment, not the light analysis
venv. `$RUN`, `$SOURCE`, `$QUOTES`, `$PARENT` and the controller configuration are
private operator inputs. Every code/helper, cohort and panel hash is frozen.

```bash
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_run.py prepare --root "$RUN" --source "$SOURCE" --quotes "$QUOTES" --parent "$PARENT"
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_run.py check --root "$RUN"
uv run --frozen --no-sync --project "$MARIN_NATIVE" --package marin-taskforge \
  python science_run.py run --root "$RUN" --concurrency 4
uv run science_export.py --root "$RUN" --output data/science_tools_v2
```

Per-episode and per-POST intents/receipts, partial and full native grades, timing,
original provider IDs, exceptions and raw task content stay private. Public
exports are allowlisted anonymous ordinals, fixed statuses and measured counters.
Carry-in exposure is reported separately from new physical attempts/scores.
Do not infer true biology difficulty from malformed answers, machine failures or
missing responses. Do not claim a completed matrix while cells are unattempted.

## State

Offline tests and the initial live checks passed for all 31 task interfaces and
positive/negative controls and both tool transports, with zero new paid calls.
Final frozen qualification and staged collection are recorded in the run artifacts.
No scientific/training clearance, automatic merge or independent second pass is
implied by this amendment.
