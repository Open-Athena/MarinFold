## Mochi-SFT on Sergey's 20 proteins

Question: how does Mochi-SFT step 400407 compare with Claude and Gemini when asked to predict contacts from sequence alone?

The exact 20 test sequences, anonymous identifiers and var_core task prompt are frozen from Sergey's PR #392 at 017a83f68cd940af5cd521e41d61f7977c68b034.

Three Mochi sessions per protein; 60 sessions total. Claude, Gemini and MarinFold predictions are reused unchanged.

## Protocol and validation

Mochi receives Python/NumPy and Bash, Read and Write tools in an empty networkless Docker container. No structure, ground truth, PDB identifier or repository file is visible to the model.

Native-only and full ConFind truth are scored separately at P@L/5 and P@L/2. Length is the full input sequence; candidate pairs use resolved residues and sequence separation of at least six.

All 2,448 precision values from 204 archived baseline sessions reproduce exactly to the published precision. The native tool-transport smoke test passed.

## Current state

As of 2026-12-05 17:14 EST: 50/60 attempts have ended and all 60 have started. No further model calls beyond the fixed attempts are being scheduled.

All outputs are preserved. Recursive output collection records all file copies and prefers the explicit requested path. Empty predictions score zero. No inference is repeated. Three analyses are fixed before accuracy scoring: normal completion required (/60 attempts), saved files with missing predictions scored zero (/60), and source-style averaging of available files within each protein. Coverage will accompany the conditional average.

No contact scores have been inspected. Final analysis waits for all 60 attempts and will report both native-only and full ConFind P@L/5 and P@L/2, with paired protein-bootstrap intervals.
