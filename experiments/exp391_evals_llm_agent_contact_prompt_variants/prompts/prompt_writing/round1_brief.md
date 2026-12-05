# Task: improve a contact-prediction prompt

You are helping refine a PROMPT that is given to a language model (Claude Fable 5.2, high effort, a headless session with
Python available) to predict a residue-residue contact map from an amino-acid sequence alone. Your job is to write ONE
improved prompt. You will not see the test proteins; the prompt will be scored on proteins you have never seen.

## How the output is scored (MarinFold's metric, figure 3 of their writeup)
- Truth: pyconfind SIDE-CHAIN contacts on the experimental structure (contact degree >= 0.001), |i-j| >= 6. About 0.94
  true contacts per residue (at |i-j|>=6): far sparser than C-beta < 8 A (about 2.07 per residue). Only 38% of
  C-beta<8 A pairs are pyconfind contacts; 81% of pyconfind contacts are C-beta<8 A.
- The model's ranked list of pairs is scored: precision of the top L/5, L/2 and L pairs (L = sequence length) and
  R-precision (top R, R = number of true contacts), all-range (|i-j|>=6) and long-range (|i-j|>=24). Unlisted pairs
  count as ranked last. The headline number is all-range P@L/5.
- Reference points on the full benchmark (P@L/5 all-range): MarinFold (a protein LM trained on contacts) 0.830,
  ESMFold 0.837, ESMFold2 0.869, AlphaFold3+MSA 0.912, Protenix-v2 single-sequence 0.279, a sequence-nearest-neighbour
  contact transfer 0.657. A perfect ranking of every pair by TRUE C-beta distance scores only 0.649 on this metric.

## The prompts tried so far (files in this directory) and their scores
Six development proteins (100-297 residues), two sessions each; mean over the 12 sessions. Session-to-session spread on
one protein is often 0.1-0.3, so differences under ~0.04 are noise.

| prompt | P@L/5 all | P@L/2 all | P@L all | R all | P@L/5 long | P@L/2 long |
|---|---|---|---|---|---|---|
| recipe_v3.txt | 0.245 | 0.194 | 0.134 | 0.129 | 0.249 | 0.140 |
|  per protein all-range P@L/5 (each session) | dev protein 1 (L=100): 0.25/0.55 ; dev protein 2 (L=136): 0.22/0.11 ; dev protein 3 (L=173): 0.21/0.21 ; dev protein 4 (L=214): 0.17/0.21 ; dev protein 5 (L=249): 0.22/0.29 ; dev protein 6 (L=297): 0.24/0.27 |||||| 
| recipe_v3_sc.txt | 0.329 | 0.238 | 0.176 | 0.175 | 0.281 | 0.191 |
|  per protein all-range P@L/5 (each session) | dev protein 1 (L=100): 0.40/0.70 ; dev protein 2 (L=136): 0.26/0.26 ; dev protein 3 (L=173): 0.12/0.21 ; dev protein 4 (L=214): 0.43/0.29 ; dev protein 5 (L=249): 0.22/0.29 ; dev protein 6 (L=297): 0.39/0.39 |||||| 
| recipe_v3_sc3d.txt | 0.297 | 0.202 | 0.151 | 0.152 | 0.236 | 0.165 |
|  per protein all-range P@L/5 (each session) | dev protein 1 (L=100): 0.55/0.65 ; dev protein 2 (L=136): 0.15/0.30 ; dev protein 3 (L=173): 0.18/0.15 ; dev protein 4 (L=214): 0.21/0.10 ; dev protein 5 (L=249): 0.20/0.31 ; dev protein 6 (L=297): 0.39/0.39 |||||| 
| recipe_v3_sc_cons.txt | 0.268 | 0.209 | 0.162 | 0.161 | 0.272 | 0.185 |
|  per protein all-range P@L/5 (each session) | dev protein 1 (L=100): 0.65/0.40 ; dev protein 2 (L=136): 0.19/0.22 ; dev protein 3 (L=173): 0.24/0.18 ; dev protein 4 (L=214): 0.12/0.17 ; dev protein 5 (L=249): 0.14/0.20 ; dev protein 6 (L=297): 0.41/0.31 |||||| 
| recipe_v3_sc_core.txt | 0.263 | 0.206 | 0.173 | 0.167 | 0.241 | 0.182 |
|  per protein all-range P@L/5 (each session) | dev protein 1 (L=100): 0.55/0.50 ; dev protein 2 (L=136): 0.19/0.19 ; dev protein 3 (L=173): 0.15/0.09 ; dev protein 4 (L=214): 0.24/0.21 ; dev protein 5 (L=249): 0.16/0.14 ; dev protein 6 (L=297): 0.41/0.34 |||||| 

Running now (results not yet in): the sc prompt asking for only L/2 pairs; recipe_v3_sc_min.txt (a minimal version
with the procedure removed); and 3 more sessions of sc per protein to test voting.

## What we learned from the errors
- v3 (C-beta definition): of its top-L/2 picks 53% were wrong under BOTH definitions (wrong topology), 28% were
  C-beta<8 A but not side-chain contacts, 19% correct. The C-beta-only hits were loose: 70% at C-beta 6.5-8 A; true
  side-chain contacts are tight (84% under 6.5 A). Glycine is never in a true contact; Ala/Ser/Thr rarely; polar and
  charged pairs make up 33% of true contacts (more than expected).
- sc (side-chain definition, drop ladder diagonals, glycine penalty, rank carefully) was the best: +34% P@L/5.
- Ranking works: in sc, the top L/5 picks are 32% correct, L/5-L/2 16%, L/2-L 10%.
- No separation band is reliable: sc precision in its top L was 0.17 at |i-j| 6-11, 0.12 at 12-23, 0.19 at 24+.
  True contacts per residue: 0.14 (6-11), 0.18 (12-23), 0.73 (24+) - most contacts are long-range.
- Adding more structured reasoning hurt every time: building a coarse 3D model (sc3d), consensus over three
  alternative topologies (sc_cons), core-packing rules (sc_core).
- The biggest remaining loss is wrong topology (about half of the top picks wrong under any definition).
- MarinFold per protein (R-precision): its single sample averages 0.41 on these six, its 100-sample consensus 0.58;
  our best prompt averages 0.18.

## Constraints on the prompt you write
- It must keep the placeholders {ID}, {SEQUENCE} and {N} (N = number of pairs to return, currently round(1.9 L)).
- Output must stay: a file {ID}/{ID}_contacts.txt with exactly N lines "i j score", ranked most to least
  confident, 1-based, i < j, j - i >= 6. (A contact-map PNG and script are optional.)
- Keep the honesty rules: sequence only; no web, databases, structure-prediction or alignment tools; say if the
  protein is recognised and how much comes from memory. (Recalling knowledge of protein families and folds from
  memory is allowed - only external lookups are not.)
- You may change anything else: definition text, strategy, procedure, ranking guidance, length.

## Deliverables (in this directory)
1. recipe_auto1.txt - the improved prompt.
2. rationale.md - at most 300 words: what you changed and why you expect it to raise P@L/5 and R-precision.
