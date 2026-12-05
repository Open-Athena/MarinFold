idate topologies to compare core burial, side-chain contacts, and linker distances; waiting for it to finish.
Waiting for the detailed Rhombus A and B bundle packing inspection to finish.
Waiting for the handedness and topology comparison with charge desolvation penalties to complete.
Waiting for the 102-degree supercoil bundle screen across geometries and topologies to complete.
Waiting for the remaining two bundle models to finish printing.
Waiting for the fine-angle Square and Rhombus comparison to finish.
Waiting for the 3D tilted square 4-helix bundle optimization to complete.
Waiting for the knobs-into-holes 3D 4-helix bundle optimization to complete.
**Output files:**
- [protein_fba9bc_contacts.txt](protein_fba9bc/protein_fba9bc_contacts.txt)
- [protein_fba9bc_script.py](protein_fba9bc/protein_fba9bc_script.py)

**Summary:**
- **Recognition:** I did not recognise `protein_fba9bc` as a specific known protein or family (high confidence only in its all-alpha class). Predictions derive from sequence amphipathicity, linker lengths, and 3D knobs-into-holes packing rather than fold memory; scores are heuristic ranks, not calibrated probabilities.
- **Secondary structure:** All-alpha (no convincing beta-sheet): H0 (1–6), `GG` turn (7–8), H1 (9–21), linker (22–26), cap H1b (27–34), turn (35–37), H2 (38–50), Gly/Pro loop (51–64), cap H2b (65–72), kink (72–74), H3 (75–91), tight turn `NEVG` (92–95), H4 (96–110), C-cap (111–116).
- **Topology:** Canonical left-handed up-down-up-down 4-helix bundle (H1↑, H2↓, H3↑, H4↓; clockwise H1–H2–H3–H4 viewed from H1 N-terminus, ~20° left-handed twist), burying 21/23 core hydrophobics while keeping H3 `83D/84D` solvent-exposed. H1b and turn 92–95 cap the top; H0, H2b, loop 51–64, and `113I/114I` cap the bottom.
- **Confidence:** Highest in the H3–H4 antiparallel hairpin (`75E–110K`, `82I/85I–102L/105I`, `78Y–109L`, forced by the 4-aa `92–95` turn) and H1–H2 core (`20F–42I`, `12I–48F`, `19I–41V`). Lowest in flexible loop/cap contacts (`51–64`, `H0`, `H1b`, `H2b`) and peripheral salt bridges.
- **Alternative topology:** An overhand `H1↓, H2↑, H3↑, H4↓` bundle (using the 24-aa `51–74` linker as an H2–H3 overhand) would preserve antiparallel H3–H4 and H1–H2 contacts but flip H1–H4 and H2–H3 into parallel packing registers.

