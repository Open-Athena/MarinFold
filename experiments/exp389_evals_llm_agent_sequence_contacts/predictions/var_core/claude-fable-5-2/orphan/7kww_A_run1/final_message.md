The contact list is written and checked: 118 lines, all with i < j and j − i ≥ 6.

**Files** (in `protein_542cc3/`)
- `protein_542cc3_contacts.txt`
- `protein_542cc3_script.py`

**Summary**
- **Recognition:** Not recognised as a specific protein or family. Nothing comes from memory of a fold; the prediction rests on sequence periodicity alone. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 4–11, β2 17–24, β3 27–32, β4 37–44, β5 47–51, C-terminal helix 53–61. Turns at DG 13–14, NG 25–26, DIET 33–36 and PS 45–46.
- **Topology:** A five-stranded antiparallel meander with pairing registers i+j = 28, 51, 69 and 91. One face is apolar (F8, F10, Y18, Y20, A22, I24, V27, I29, I31, F40, I44, I47, I49). The helix (V54, I57, M61) lies diagonally across that face.
- **Most confident:** Cross-strand pairs on the apolar face: 8–20, 10–18, 20–31, 29–40, 40–51, 42–49, 31–38, 27–42, 22–29, plus 5–23 on the opposite face.
- **Least confident:** Helix-to-sheet pairs (31–57, 20–61, 8–61, 40–54) and the low-ranked pairs between non-adjacent strands (e.g. 24–44, 18–31).
- **Main alternative:** The β1–β2 register could shift by one (i+j = 27), replacing 8–20 and 10–18 with 9–18 and 5–22. Separately, the sheet could close into a small barrel with β1 against β5, and the helix would then cover the I24/V27/I44/I47/I49 cluster instead.
