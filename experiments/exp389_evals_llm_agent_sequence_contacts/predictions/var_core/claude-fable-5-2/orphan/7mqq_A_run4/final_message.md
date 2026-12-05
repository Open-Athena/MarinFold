The contact list and script are written and pass the format checks (215 unique lines, i < j, j − i ≥ 6, no glycines).

**Files**
- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**
- **Recognition:** I did not recognise a specific protein. The strand/helix pattern suggests a PH-like β-sandwich with a C-terminal helix (low confidence). About 30% of the prediction is fold memory (strand neighbours, helix placement); the rest is sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–12, β2 15–20, long loop 21–46, β3 47–55, β4 60–67, β5 72–76, β6 80–85, β7 89–95, helix 96–110.
- **Topology:** all-antiparallel meander β1-β2-β3-β4 (sheet 1) and β5-β6-β7 (sheet 2), with β7 pairing back onto the start of β1. Core layer: I8, I19, I50, T66, I73, I83, I91. The helix caps the β1/β7 end (L7, L20, L90, L94).
- **Most confident:** hairpin pairs 83–91, 81–93, 8–19, 7–20, 10–17, 84–90, then β3/β4 pairs 54–62, 52–64, 51–65.
- **Least confident:** β2–β3 and β7–β1 registers, cross-sheet core pairs, helix-to-sheet contacts, and loop 21–46 contacts.
- **Main alternative:** residues 89–110 form one long helix packing on a five-stranded SH3-like barrel. That would remove all β6–β7 and β7–β1 pairs. A one-residue β3/β4 register shift (51–64, 50–65) is hedged at lower rank.
