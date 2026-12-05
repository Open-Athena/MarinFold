Files (230 lines, format checked: i < j, j − i ≥ 6, no duplicates):

- `protein_578de4/protein_578de4_contacts.txt`
- `protein_578de4/protein_578de4_script.py`

**Summary**

- **Recognition:** Not recognised. The six-cysteine layout loosely recalls ML-domain, 6-Cys and cystine-knot proteins, but none fits, so essentially nothing comes from fold memory. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** strands A 3–9, B 12–16, C 22–29, D 44–51, E 55–62, G 89–96, H 108–113, I 117–121. F 72–84 is either a strand or an amphipathic helix. 30–43 and 97–107 are loops.
- **Topology assumed:** antiparallel hairpins A–B, D–E (GN turn), F–G, H–I (NPN turn). Sheet 1 is H–I–A–B–C with A–I antiparallel; sheet 2 is D–E–F–G, packed face to face. Disulfides: 3–119, plus the 22/26 and 69/71 cysteines paired with each other.
- **Most confident:** 3–119, D–E ladder pairs (48–59, 47–60, 46–61, 45–62), 80–93, and the 22/26–69/71 pairs (both pairings listed).
- **Least confident:** inter-sheet hydrophobic pairs (e.g. V6/V8 with I56/I76/W78), which are generic guesses, and the H–I and A–B registers.
- **Main alternative:** F as a helix packing on E and G. That would replace the F–G ladder with 81–91, 77–93 and 76–95, and make the fold α+β rather than a sandwich.
