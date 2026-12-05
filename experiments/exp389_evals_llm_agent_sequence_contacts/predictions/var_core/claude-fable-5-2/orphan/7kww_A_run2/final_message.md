Files (118 lines, format checked: unique pairs, i < j, j − i ≥ 6):
- `protein_542cc3/protein_542cc3_contacts.txt`
- `protein_542cc3/protein_542cc3_script.py`

**Summary**

- **Recognition:** I did not recognise the protein or its family. Nothing comes from memory of a specific fold; the prediction is sequence pattern plus general β-hairpin geometry. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–11, β2 16–25, β3 27–32, β4 37–44, β5 47–50, C-terminal helix 53–62. Turns are at 12–15 (TDGK), 25–26 (NG) and 45–46 (PS), with a loop at 33–36.
- **Topology:** a five-stranded antiparallel meander of tight hairpins, with registers i + j = 27, 51, 69 and 91. One face is buried (V5, L9, Y18, Y20, A22, I24, V27, I29, I31, F40, I44, I47, I49). The helix (V54, I57, M61) is assumed to pack on that face around F40.
- **Most confident:** cross-strand pairs on the buried face — 20–31, 9–18, 29–40, 22–29, 5–20, 5–22, 18–31, 20–29.
- **Least confident:** all helix–sheet pairs, the β4/β5 register, and contacts between non-adjacent strands.
- **Main alternative:** the sheet curls into an SH3-like barrel, with β1 pairing in parallel with β5 and the helix capping one end. That would keep the hairpin pairs but replace most helix–sheet pairs with β1–β5 and cross-barrel contacts (L9/V5 with I29, I31, F40, I47, I49).
