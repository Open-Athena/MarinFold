The prediction is written and validated: 323 unique pairs, all with i < j and j − i ≥ 6, built from the correct 170-residue sequence.

- `protein_bc2093/protein_bc2093_contacts.txt`
- `protein_bc2093/protein_bc2093_script.py`

**Summary**

- **Recognition:** I did not recognise the protein or its family (it looks archaeal/thermophilic). Nothing comes from memory of a specific fold; scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 11–14, β2 19–26, β3 29–34, β4 37–43, αA 49–59, αB 62–71, β5 77–83, αC 86–93, β6 98–104, β7 106–116, β8 119–127, β9 132–136, β10 142–149, αD 156–168.
- **Topology assumed:** an N-terminal antiparallel meander β1-β2-β3-β4 with the αA/αB helical hairpin packed on one face, and a C-terminal antiparallel meander β6–β10 covered by αD. β5-αC-β6 is treated as a possible parallel β-α-β link.
- **Most confident:** cross-strand pairs in the three tight hairpins with DG/NG turns: β2-β3 (24-31, 23-32, 22-33), β3-β4 (32-39, 30-41, 31-40) and β7-β8 (114-121, 112-123, 110-125).
- **Least confident:** the β9-β10 register, β6 pairing, helix-to-sheet packing, and all contacts between the two halves.
- **Main alternative:** β6 pairs in parallel with β5 instead of forming a hairpin with β7, giving one mixed sheet or barrel. That would replace the 98–103/106–111 pairs with 78–83/99–104 pairs and change the inter-domain packing.
