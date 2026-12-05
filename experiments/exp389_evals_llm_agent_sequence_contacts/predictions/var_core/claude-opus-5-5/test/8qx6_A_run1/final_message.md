I wrote the files below. The contacts file has 314 lines, and every pair has i < j and j − i ≥ 6.

- `protein_d37529/protein_d37529_contacts.txt`
- `protein_d37529/protein_d37529_script.py`

**Summary**
- **Recognition:** The protein looks like a carbohydrate-binding module (CBM4/9- or CBM22-type), a β-sandwich of about 165 residues. The C-terminal "GDFYIDDIEQ" motif is typical of that family. I'm moderately sure of the family but don't remember its exact strand order. So only the overall fold (two sheets packed face to face) comes from memory. The strand pairings come from the sequence itself: the tight turns and the alternating hydrophobic pattern.
- **Strands:** 2–8, 11–17, 21–27, 39–46, 50–58, 69–77, 79–88, 97–103, 108–116, (121–124), 132–136, 139–149, 156–164. I predict no helices.
- **Topology assumed:** two antiparallel sheets. Sheet 1 runs C(21–27)–B(11–17)–A(2–8)–M(156–164)–L(139–149)–K(132–136), with A pairing M so the two ends of the chain sit side by side. Sheet 2 runs D(39–46)–E(50–58)–F(69–77)–G(79–88)–I(108–116)–H(97–103). The inward faces of the two sheets pack into the core.
- **Most confident:** pairs across the hairpins with tight turns, such as 149–157, 147–159, 71–85, 73–83, 99–113, 101–111 and 6–14.
- **Least confident:** pairs between the two sheets, which I down-weighted, and pairs on the solvent-facing side.
- **Main alternative:** a classic jelly roll, where the pairings A–M, E–F and G–I would change. The hairpin contacts would mostly survive, but the long-range pairs between strands and between sheets would shift.

The scores are heuristic ranks, not probabilities.
