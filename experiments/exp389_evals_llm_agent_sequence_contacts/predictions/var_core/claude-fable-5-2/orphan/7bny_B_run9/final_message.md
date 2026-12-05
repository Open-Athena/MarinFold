The contact list and its script are written: 266 lines, all `i < j`, `j − i ≥ 6`, no duplicates.

- `protein_36765b/protein_36765b_contacts.txt`
- `protein_36765b/protein_36765b_script.py`

**Summary**

- **Recognition:** I did not recognise the protein or its family. Nothing comes from memory of a specific fold; everything is from sequence periodicity plus generic α/β packing rules. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 12–19, α1 24–45 (amphipathic, possible kink at G32), β2 49–55, loop 56–73, β3 72–80, β4 85–94, α2 101–112, β5 113–123, β6 126–137.
- **Topology assumed:** one mixed sheet with both helices on one face. β1-α1-β2 and β4-α2-β5 are parallel crossovers; β3/β4 and β5/β6 are antiparallel hairpins. Other neighbours for β1 (β5, β4) are added at lower weight.
- **Most confident:** the β3/β4 hairpin (75–90, 79–86), the β5/β6 hairpin (117–132, 115–134, 121–128), and helix-to-flanking-strand contacts (17–28, 15–35, 42–51, 107–115).
- **Least confident:** hairpin registers (especially β5/β6, which could shift by 2–4), which strands neighbour β1, and all contacts involving the 56–73 loop and the N-terminus.
- **Main alternative:** a split β-α-β (ferredoxin-like) arrangement with β4 or β5 between β1 and β2. That would replace the β1–β2 pairs with β1–β4/β1–β5 pairs and move α1 over β3/β4.
