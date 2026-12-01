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
Source hashes verified; 300 items selected from 630 provisional candidates.
77 source components; longest selected prompt 752 UTF-8 bytes.
All 16 routes passed public metadata checks, not live inference qualification.
49 offline tests pass; Ruff and Pyrefly pass.
No new solver calls or API spend. Collection blocked on an OpenRouter credential.

## Scope limit
Questions and reference keys are model-screened, not independently scientifically validated or rights-cleared.
This is a private key-agreement diagnostic, not a validated biology exam or a training dataset.
No frozen BioTasks held-out inputs/outcomes are used.
No claim of transfer to tool-using tasks or the qualified GRPO policy.
