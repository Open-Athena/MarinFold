I wrote both files. The contact file has exactly 230 lines in the format "i j score", with i < j and j − i ≥ 6. The scores are heuristic ranks, not probabilities.

- `protein_578de4/protein_578de4_contacts.txt`
- `protein_578de4/protein_578de4_script.py`

**Summary**

- **Recognition:** I didn't recognise the exact protein. Its cysteine pattern (C3 near the start and C119 near the end, CxxxC at 22/26, CxC at 69/71) suggests the ML/MD-2-like lipid-recognition family (Der p 2, NPC2), but I'm only moderately sure. About 30% of the prediction comes from memory: the C3–C119 disulfide and the Ig-like strand layout. The rest comes from the sequence pattern.
- **Secondary structure (all β):** strands at 4–9, 11–17, 21–27 (weak), 41–52, 55–62, 72–84, 90–96, 107–113 and 116–121. 29–40 may be a short helix or a loop.
- **Topology:** four antiparallel hairpins: 4–9/11–17, 44–52/55–62, 72–84/90–96 and 107–113/116–121. Sheet I is A(4–9), B(11–17) and E(72–84). Sheet II is C′(55–62), C(41–52), F(90–96) and G(107–113). The last strand (116–121) pairs with the first, tied by the 3–119 disulfide. Core faces pack across the two sheets.
- **Most confident:** C3–C119 and the pairs straight across each hairpin (47–60, 6–14, 84–91, 110–119).
- **Least confident:** the pairings between hairpins (B–E, C–F, F–G) and the contacts across the sandwich between the two sheets.
- **Main alternative:** a closed barrel or different strand partners, such as E pairing with C instead of B, with each strand shifted by one or two residues. That would keep the hairpin contacts but replace most of the long-range ones.
