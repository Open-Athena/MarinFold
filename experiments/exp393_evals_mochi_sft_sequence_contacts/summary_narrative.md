## Mochi-SFT on Sergey's 20 proteins

Question: how does Mochi-SFT step 400407 compare with Claude and Gemini when asked to predict contacts from sequence alone?

The exact 20 test sequences, anonymous identifiers and var_core task prompt are frozen from Sergey's PR #392 at 017a83f68cd940af5cd521e41d61f7977c68b034.

Three Mochi sessions per protein; 60 sessions total. Claude, Gemini and MarinFold predictions are reused unchanged.

## Protocol and validation

Mochi receives Python/NumPy and Bash, Read and Write tools in an empty networkless Docker container. No structure, ground truth, PDB identifier or repository file is visible to the model.

Native-only and full ConFind truth are scored separately at P@L/5 and P@L/2. Length is the full input sequence; candidate pairs use resolved residues and sequence separation of at least six.

All 2,448 precision values from 204 archived baseline sessions reproduce exactly to the published precision. The native tool-transport smoke test passed.

## Current state

The 60 Mochi sessions are running with fixed prompts, model, temperature and budgets. Each attempt saves its raw token requests, responses, tool transcript, generated files and timings.

Results will average sessions within each protein and then average the 20 proteins equally. Paired bootstrap intervals resample proteins. No target, prompt or checkpoint selection uses the test scores.
