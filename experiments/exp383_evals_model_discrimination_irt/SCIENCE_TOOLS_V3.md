# Workspace and answer-submission qualification (v3)

User authorization remains: fix the harness, then finish the run under the same
$50 total study ceiling. The paid v2 qualification wave was stopped after its
16 preselected cells. Shell execution worked, but it exposed two remaining
harness handoffs. Do not pool either qualification phase with this fresh matrix.

## Why the v2 wave was superseded

Native TaskCompendium installs worker resources at `/<resource.path>`. A task
with unspecified working directory starts its shell in `/workspace`; a statement
that an input is in the working directory was therefore false without an alias.
Some models searched the filesystem successfully; others reported inputs missing.
The earlier scripted positive answers did not detect this placement mismatch.

Several models did calculate the correct-shaped results but added final prose,
which the source task's strict JSON delivery contract rejected. Asking for bare
JSON in a prompt was not a reliable agent finalization mechanism. This is not
evidence that those models cannot compute the task.

The v2 wave made 84 POSTs with $0.289432203 known charges and $0.13557760 unknown
reservations. Combined v1+v2 exposure is **$0.704668288 known + $0.718043980 held
= $1.422712268 conservative local exposure**. The original key-usage baseline and
maximum observed shared-key floor still carry forward. No past charge or unknown
POST is cleared or retried by this amendment.

## Qualified workspace wrapper

`science_workspace.py` wraps the exposed native `ShellHarness` API; there are no
runtime library monkey-patches. Before ANY model call:

1. Enumerate only the task's declared **worker** resources, never verifier files.
2. Check the installed absolute input exists and its SHA-256 matches the exact
   bytes in the frozen TaskSpec.
3. Add an alias at the same relative path under the actual shell cwd, without
   moving or rewriting the source file. Existing different targets are rejected,
   not overwritten.
4. Verify the cwd alias reads the exact same bytes.

The actor receives actual cwd and solver-input inventory in its runtime envelope,
so stale narrative paths do not silently hide its inputs. Every task's live
positive AND negative control is replayed through this same wrapper, which now
checks actual input availability—not merely a precomputed final answer.

## Explicit submission channel, defined BEFORE collection

Native routes receive two functions: the existing shell and **`submit_answer`**.
The latter accepts `{ "answer": <the task's required JSON object> }`. API
`tool_choice=required` makes shell/action versus final submission explicit.
A sole submit call delivers its JSON value to the original grader; prose is
agent commentary rather than the task answer. Mixed shell+submit calls, malformed
envelopes, duplicate keys and non-finite submission values are rejected.

The three text-only routes retain their explicit shell adapter and receive a
parallel final channel: a bare JSON object or exactly ONE closed `json` fence.
The fence's JSON value is submitted; surrounding prose is channel commentary.
No arbitrary search for embedded JSON, fuzzy answer matching, repaired numbers,
missing-field filling, code regeneration or answer-key-aware parsing is allowed.
Bare final text without a recognized submission channel remains unmodified and
may fail. Raw responses and channel mappings remain private audit evidence.

This is an agent transport contract, not post-hoc answer repair. It changes the
old raw-message delivery profile explicitly; consequently v1/v2 observations are
not pooled with v3. Task instruction, input bytes, actual answer object and native
grader/tolerances are unchanged. No answer keys, reference values or task-specific
output schemas are sent to providers to implement this channel.

## Fixed execution and budget

Retain 31 reviewed tasks × 16 pinned model/provider routes = **496 new episodes**,
13 native-tool routes and three text routes. Retain the v2 execution limits:
16 responses, 8192 output tokens/response, 16384 total output including reasoning,
131072 cumulative-input admission guard, no compaction, provider-default thinking,
temperature zero/top-p one. Async POST deadlines/cancellation, denied egress,
credential-free actor/verifier separation, source/native-code pins, per-POST
full-context reservations and zero automatic paid retries remain mandatory.

The **$45 dispatch guard covers ALL three phases**, with $5 headroom to the $50
study cap. A read-only snapshot of the entire prior ledger is imported once into
negative-ID carry rows. Nested amendments preserve all exposure exactly once and
never turn old rows back into current positive IDs. Old observations stay in
separate files. If the budget cannot finish the matrix, stop with missing cells;
never quietly shrink the panel or fabricate zeros.

The first task per route is a qualification wave INCLUDED in the final matrix.
Before the rest is dispatched, require no unexpected infrastructure/contract
failure, fewer than four protocol-envelope failures, and at least 12 usable native
grades out of 16. This tests input/tool/final-delivery availability, **NOT whether
any answer is correct**: sixteen valid but entirely wrong answers pass the gate.
Provider errors remain missing, with no replacement model or paid resampling.

## Evidence and operations

Scripted tests passed for all 31 live task interfaces, input staging, positive and
negative controls, native/text execution and both explicit submission channels.
They also verify actor secret/grader isolation and cloud-metadata egress denial.
Tests cover ordered blocks/Python/cwd persistence, exact source bytes, collision
refusal, native function/reasoning history, value-preserving submission channels,
async cancellation and nested carry-in accounting. These are infrastructure
qualifications, not independent scientific/reference/rights/eval-overlap clearance.

Use the same commands as v2 (`science_run.py prepare/check/run`), with a FRESH
private root and `--parent` pointing to the stopped v2 qualification ledger.
Implementation/helper hashes and the frozen protocol distinguish v3. Export only
allowlisted scalars with `science_export.py`; never expose question text, original
IDs, references, raw response IDs, endpoints, credentials or exceptions.

New matrix results live under `data/science_tools_v3/`; the old qualification
artifacts remain under their original directories. No training approval or
quality conclusion is implied by running the matrix.
