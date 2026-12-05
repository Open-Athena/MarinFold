The contact list and its generating script are written; the list has exactly 323 unique lines, all with i < j and j − i ≥ 6.

- `protein_bc2093/protein_bc2093_contacts.txt`
- `protein_bc2093/protein_bc2093_script.py`

**Summary**

- **Recognition:** not recognised. It looks like an archaeal, Cys-rich, β-rich protein. Nothing comes from memory of a specific fold; scores are heuristic ranks, not probabilities.
- **Secondary structure:** β0 11–14, βA 19–26, βB 29–34, βC 37–43, α1 46–58, α2 63–74, β1 78–83, short helix 86–93, β2 99–104, β3 109–116, β4 120–127, β5 132–137, β6 141–149, αC 155–169.
- **Topology assumed:** an N-terminal antiparallel meander β0-βA-βB-βC, with the α1/α2 antiparallel pair packing on one sheet face. The C-terminal part is an antiparallel meander β2-β3-β4-β5-β6, barrel-like, with β1 and αC packing on it.
- **Most confident:** cross-strand pairs in the tight DG/NG hairpins, e.g. 24–31, 23–32, 22–33, 32–39, 30–41, 31–40, 114–121.
- **Least confident:** the β0/βA, β2/β3, β4/β5 and β5/β6 registers (spread over several alternatives), and all tertiary contacts: helix–sheet, β1 partners, barrel closure β2–β6, and Cys–Cys pairs.
- **Main alternative:** a single α/β domain in which βC pairs with β1 and the C-terminal strands form a sandwich. That would replace most of the low-ranked tertiary pairs but keep the hairpin pairs.
