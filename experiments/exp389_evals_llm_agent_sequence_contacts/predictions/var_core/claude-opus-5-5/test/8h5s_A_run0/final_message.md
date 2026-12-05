I wrote both files:

- `protein_4c435d/protein_4c435d_contacts.txt` (494 lines)
- `protein_4c435d/protein_4c435d_script.py`

The scores only rank the pairs; they are not probabilities. Nothing was checked against a structure.

**Recognition:** This is a HAD-superfamily phosphatase, probably subfamily IA (C1 cap). I'm fairly sure: it has motif I `FDLDGVL` (D27, D29), motif II `VVSS` (S153), motif III `GKP` (K188) and motif IV `FED` (E212/D213). Most of the prediction (about 70%) comes from my memory of the HAD fold. Burial periodicity only placed the helix faces.

**Secondary structure (estimated):** residues 1–17 disordered tag; β1 21–27; cap helices α1 35–58, α2 79–93, α3 105–127; core helix α4 134–146; β2 148–153; α5 156–167; β3 171–176; α6 192–203; β4 207–212; α7 214–224; β5 226–231; α8 236–247; β6 250–254; C-terminal helix 255–260.

**Topology:** a parallel sheet in the order β3-β2-β1-β4-β5-β6, with all strand ends aligned at the active site. α4 and α5 sit on one face; α6–α8 sit on the other. The cap is a three-helix bundle (α1–α3).

**Confidence:** Highest for the β1–β2, β1–β4 and β4–β5 pairings and the catalytic contacts (D27 with K188, D213 and S153). Lowest for β3 and β6, the cap-bundle registers and the loop between residues 59 and 77.

**Main alternative:** a one-residue shift in the β1–β4 or β3 register, or a cap with a different helix arrangement. That would swap most of the strand-pair and cap contacts.
