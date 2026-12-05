The contact list and its script are written; the list has exactly 215 lines, all with i < j and j − i ≥ 6.

- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**

- **Recognition:** No specific protein recognised. I assumed a PH-like fold (seven strands plus a C-terminal amphipathic helix, as in PH/EVH1/Ran-binding domains) with low-to-moderate confidence. Only the topology comes from memory of that fold; registers and burial come from the sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–12, β2 16–22, long loop 23–47 (probably disordered), β3 48–55, β4 60–67, β5 72–76, β6 79–85, β7 88–97, helix 99–111.
- **Topology:** Antiparallel meander β1-β2-β3-β4 forming one sheet and β5-β6-β7 the other, with β1 also pairing with β7 to close the sandwich. The helix caps the bottom opening, with F97, V103, F104 and F107 pointing into the core.
- **Most confident:** Hairpin ladder pairs: β1–β2 (7-20, 8-19, 10-17), β6–β7 (83-91, 81-93, 84-90), β3–β4 (49-65, 54-62, 51-65).
- **Least confident:** β2–β3 and β1–β7 registers, cross-sheet core pairs, helix–core pairs, and anything involving the 23–47 loop.
- **Main alternative:** The β6–β7 and β3–β4 hairpins shifted by one residue, which flips which face of β7 and β3 is buried. That would favour a two-layer fold with the helix packed on a sheet face, changing most long-range pairs.
