Both files are written, and the list has exactly 215 unique lines with i < j and j − i ≥ 6:

- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**

- **Recognition:** I did not recognise the specific protein. The pattern of seven strands followed by a C-terminal amphipathic helix suggests a PH-domain-like sandwich, with low-to-moderate confidence. Strand pairing order and helix placement come from memory of that fold; registers and burial come from the sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–12, β2 16–25, a probably disordered loop 26–47, β3 48–55, β4 60–66, β5 72–76, β6 79–85, β7 88–95, helix 97–110.
- **Topology:** one continuous antiparallel meander ordered 5-6-7-1-2-3-4, folded into a sandwich (β1–β4 against β5–β7). The helix caps the end where β1 starts and β7 ends.
- **Most confident:** the β5–β6 and β6–β7 hairpin core pairs (73–83, 75–81, 83–91, 81–93), then β1–β2 (8–19, 10–17) and β3–β4 (51–64).
- **Least confident:** cross-sandwich pairs, helix-to-sheet pairs, the β2–β3 register and anything involving the 26–47 loop.
- **Main alternative:** β7 and β3/β4 flipped by one residue, so that L90/A92/L94 and I50/R52/L54 face the core. That would swap the β6–β7, β1–β7, β2–β3 and β3–β4 pairs to the opposite parity (e.g. 83–90, 81–92).
