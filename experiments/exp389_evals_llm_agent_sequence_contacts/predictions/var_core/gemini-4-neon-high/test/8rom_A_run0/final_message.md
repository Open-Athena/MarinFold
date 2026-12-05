I am optimizing the 3D coarse-grained helix-sheet packing model to verify clash-free geometry and inspect all interface contacts; waiting for the optimization script to finish.
- [protein_fef4d8_contacts.txt](protein_fef4d8/protein_fef4d8_contacts.txt)
- [protein_fef4d8_script.py](protein_fef4d8/protein_fef4d8_script.py)

**Summary**

I recognise `protein_fef4d8` with high confidence as the C-terminal FMN adenylyltransferase (FMNAT) domain of eukaryotic FAD synthetase (FLAD1/FAD1; PAPS-reductase/HUP Rossmann-fold superfamily, preceded by a 4-residue `GSHM` tag), indicated by conserved `FNGGKDCT` PP-loop, `FPE`, `GTRRT`, `DPYSCSLCP...PLLDWT`, and `YCILYDRGYTSLG` motifs. Roughly 60% of the global fold comes from memory of the FAD1/CysH architecture and 40% from single-sequence amphipathicity, helical-wheel burial, and cross-strand steric/electrostatic register analysis.

**Secondary structure:** αN1 (6–20), αN2 (26–43), β1 (47–53), α1 (59–72), β2 (80–86), α2 (93–103), β3 (106–111), α3 (115–126), β4 (131–137), Pro-rich flavin flap (141–167), α4 (168–182), β5 (184–190), C-terminal flavin motif (191–202).

**Topology:** 5-stranded parallel β-sheet ordered β3–β2–β1–β4–β5; Face A packs α2 (β3–β2), α1 (β2–β1), αN2 (β1–β4), and antiparallel αN1 (αN2/β5 edge); Face B packs diagonal α3 (β3→β4) and α4 (β4–β5).

**Confidence (heuristic ranks, not calibrated probabilities):** Highest in direct parallel β-ladder pairs (e.g., F52–I85, I82–L107, L134–I187, R86–E111) and core α1–α4/sheet anchors; lowest in the Pro-rich flap (141–167), C-terminal tail, and peripheral αN1 contacts.

**Main alternative:** A 1-residue β1–β4 register shift would swap β1–β4 pairs (to C49–A132, V50–V133, F52–M135) and invert β4/β5 face-to-helix assignments; alternatively, αN1 packing against αN2/α1 rather than β5 would eliminate αN1–β5 contacts.

