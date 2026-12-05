Files:
- `protein_a1a09b/protein_a1a09b_contacts.txt` (538 lines, format checked)
- `protein_a1a09b/protein_a1a09b_script.py`

**Recognition.** Class III periplasmic binding protein (FhuD/BtuF/FeuA-like siderophore binder); fairly sure of the family, not the exact protein. Topology is mostly from memory of that fold; strand registers and buried faces come from the sequence pattern. Scores are heuristic ranks, not probabilities.

**Secondary structure.**
- N-domain: β1 29–33, α1 35–46, β2 48–52, β2′ 69–72, α2 75–83, β3 85–90, α3 93–103, β4 104–109, α4 113–126.
- Linker helix: 128–153.
- C-domain: βA 158–166, βB 170–175, helix 181–190, extended 196–206, helix 207–217, βC 220–225, helix 232–246, βD 250–254, C-terminal helix 264–279.

**Topology.** N-domain sheet is parallel, order 2′-2-1-3-4, with α1/α4 on one face and α2/α3 on the other. C-domain has a βA–βB antiparallel hairpin, then parallel βA–βC–βD. The linker helix packs on α4 and on βA and the C-terminal helix.

**Confidence.** Highest: ladder pairs β1–β2, β1–β3, β3–β4, βA–βB, βA–βC, βC–βD. Lowest: helix-to-sheet face assignments, N-terminal hairpin 14–23, segment 196–206, aromatic loop 258–261, linker-helix packing.

**Alternative.** A one-residue register shift in any parallel ladder would move that ladder's top pairs to the other sheet face and invalidate them. Swapping which helices cover which sheet face would change the helix–strand pairs only.
