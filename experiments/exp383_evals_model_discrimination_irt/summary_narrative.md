# Model-discrimination IRT pilot

## Question
Can frozen respondent thresholds and positive slopes rank new tasks with fewer model probes than a full panel?
Compare anchored 1PL against model-discrimination/transposed 2PL.
Full-panel references are estimates, not ground truth.

## Frozen collection
300 provisional biology MCQs; 16 model/provider routes; 4,800 planned requests.
One full pass, not two. No physical retries, prompt repairs or route fallback.
Temperature zero, top-p one, generous 16,384-token completion allowance.
$80 dispatch ceiling inside a $100 authorized maximum, including outstanding worst-case reservations.
Respecting the spend bound takes precedence over finishing the matrix.

## Reuse observations, not paid calls
Fit respondent parameters on approximately 90% of source components and freeze them.
Replay random, ability-spanning and information-per-dollar probing on the remaining 10%.
Repeat source-grouped splits; bootstrap whole source components; test leave-source-out sensitivity.
All these analyses reuse the same responses without another model call.

## Guard against optimistic evidence
Evaluate unprobed-response Brier/log loss as well as tie-aware rank agreement.
Compare both methods against common full-bank references.
Missing/infrastructure/truncated outcomes stay missing; format-zero scoring is a separate sensitivity.
Common-panel 1PL ranks equal raw-count ranks by construction.
Resampling does not measure fresh-response randomness.

## Current state
Key found privately; 366/4,800 responses collected before repeated upstream 429 stopped dispatch.
232 strict decoded outcomes; 132 format failures; 2 provider errors. No repeated pairs.
Known charges $0.0969; conservative bound including unresolved reservations $0.1284.
4,434 cells unattempted; no automatic continuation or real-data IRT fit.
60 offline tests, Ruff and Pyrefly pass; raw receipts archived privately and hash verified.

## Parsing sensitivity, not new calls
Several models wrap JSON in Markdown fences. Frozen strict scoring remains intact.
Separately labeled post-hoc wrapper-only parsing recovers 123 explicit answers.
355 decoded outcomes, 9 remaining format failures, 2 provider errors.
No repair calls, free-form answer searching, receipt changes or truncated-answer recovery.
The complete reference-matrix comparison is still pending.

## Scope limit
Questions and reference keys are model-screened, not independently scientifically validated or rights-cleared.
This is a private key-agreement diagnostic, not a validated biology exam or a training dataset.
No frozen BioTasks held-out inputs/outcomes are used.
No claim of transfer to tool-using tasks or the qualified GRPO policy.
