I wrote all 384 ranked pairs. The scores are heuristic ranks, not probabilities, and nothing was checked against a structure.

**Files**
- `protein_fef4d8/protein_fef4d8_contacts.txt`
- `protein_fef4d8/protein_fef4d8_script.py`

**Summary**
- **Recognition:** The motif "LCVGFNGGKDC" marks the adenine nucleotide alpha hydrolase (ANH) fold, most likely the PAPS reductase / FAD synthetase-like branch. I'm moderately sure (~70%). About 60% of the prediction comes from memory of that fold (the strand order); the rest comes from hydrophobic periodicity in the sequence.
- **Secondary structure (assumed):** helix 7–20, helix 25–45, β1 47–52, P-loop 53–57, αA 57–72, β2 79–86, αB 92–106, β3 107–112, αC 115–127, β4 130–135, a long lid loop with a CxxC pair (136–158), β5 159–164, C-terminal helix 168–182, and the C-terminal "YCILY" segment (184–191) as an edge strand.
- **Topology:** a five-stranded parallel sheet in the order β3-β2-β1-β4-β5. αA and αB sit on one face; αC, the C-terminal helix and the N-terminal helices sit on the other.
- **Most confident:** the parallel pairings β1–β2 (48–80, 50–82, 52–84), β1–β4 (52–135) and β2–β3 (around 83–110).
- **Least confident:** where the N-terminal helices pack, the lid/Cys-cluster pairs (145/148 with 186), and the C-terminal tail.
- **Main alternative:** a different strand register (shifted by ±1–2 residues), or the C-terminal region not forming an edge strand. Either would move the pairings within each strand pair, but the strand order would stay the same.
