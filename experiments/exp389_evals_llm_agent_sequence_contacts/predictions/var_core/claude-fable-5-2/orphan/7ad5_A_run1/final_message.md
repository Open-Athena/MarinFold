The contact list is written and checked: 230 lines, all with i < j and j − i ≥ 6, no duplicates.

**Files**
- `protein_578de4/protein_578de4_contacts.txt`
- `protein_578de4/protein_578de4_script.py`

**Summary**

- **Recognition:** Not recognised. Nothing comes from memory of a specific fold; the prediction rests on sequence periodicity, turn motifs and the cysteine pattern (CxxxC in a helix, CxC in a strand). Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–14, helix 18–37, β2 41–51, β3 55–62, β4 69–84, β5 89–97, β6 108–114.
- **Topology:** One twisted antiparallel meander sheet, order β2-β3-β4-β5-β6-β1. Hairpin turns are at G53–N54 and D85–S88. β3 pairs with the N-terminal half of β4 and β5 with the C-terminal half. The helix crosses the β2/β3/β4 face antiparallel to β4, tied by Cys22–Cys71 and Cys26–Cys69. Cys3–Cys119 follows from the β1–β6 register.
- **Most confident:** The disulfides and the two hairpin ladders, e.g. 48–59, 47–60, 45–62, 78–95, 80–93.
- **Least confident:** Helix-to-sheet pairs, the β3–β4 and β5–β6 registers (both alternatives listed), and contacts of loop 98–107.
- **Main alternative:** A cysteine-stabilised α/β-like arrangement with the helix parallel to β4 (Cys22–Cys69, Cys26–Cys71, kept at ranks 9–10) and β1 pairing beside β4's N-terminal half. That would replace the β1–β6 ladder and most helix–β2 contacts. A one-residue shift of the β4–β5 hairpin is also hedged.
