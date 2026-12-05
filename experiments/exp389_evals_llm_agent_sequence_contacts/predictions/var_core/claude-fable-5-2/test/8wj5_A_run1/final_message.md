The prediction is written and validated: 266 lines, all with i < j and j − i ≥ 6, no glycines.

**Files**
- `protein_8dd5eb/protein_8dd5eb_contacts.txt`
- `protein_8dd5eb/protein_8dd5eb_script.py`

**Summary**

- **Recognition:** Not a specific protein. It looks like a Plasmodium-type PH (pleckstrin-homology) domain; I am moderately sure. Roughly half the prediction comes from memory of the PH fold, the rest from hydrophobic periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 12–16, β2 23–28, β3 33–38, β4/5 49–55 (one bent strand), β6 64–69, β7 75–81, helix 83–95; then β8 98–103, β9 109–115, β10 118–124, helix 127–139.
- **Topology:** An all-antiparallel up-and-down flattened barrel, with β1 pairing β7 to close it. Helix 83–95 caps the bottom, with F92 in the conserved-Trp role. The C-terminal β-β-β-α extension is treated as a mini-sheet with its own helix, loosely placed on the exposed face of β1–β4.
- **Most confident:** Cross-strand pairs in the tight hairpins β2/β3 (26–35, 24–37, 25–36), β9/β10 (112–121, 110–123, 111–122), β6/β7 (67–77, 65–79) and β1/β2 (13–26, 15–24).
- **Least confident:** Helix-to-core pairs, β3/β4 register, and all extension-to-PH pairs.
- **Main alternative:** Helix 127–139 (W135) is the true PH capping helix, with 118–124 as the last barrel strand pairing β1. That would replace the F92–core and β1/β7 contacts with W135–core and β1/β10 contacts.
