The contact list is written and validated (384 lines, all `i < j`, `j − i ≥ 6`, no duplicates); nothing was checked against a structure, by design.

**Files**
- `protein_fef4d8/protein_fef4d8_contacts.txt`
- `protein_fef4d8/protein_fef4d8_script.py`

**Summary**
- **Recognition:** PAPS-reductase-like / FAD-synthetase (FMN adenylyltransferase) domain, from the PP-loop `NGGKD` and the `GTRR` and `NPLLDW` motifs. I am fairly sure of the family. Sheet order and helix sides come from memory of that fold; registers and helix phases come from the sequence pattern.
- **Elements:** α0 5–20, α1 24–45, β1 47–52, α2 58–71, β2 80–86, α3 92–106, β3 107–113, α4 115–127, β4 130–136, edge strand 145–151, β5 159–164, α5 170–182, C-terminal segment 183–197 (unmodelled).
- **Topology:** sheet order β3-β2-β1-β4-β5 all parallel, with 145–151 antiparallel on the β5 edge. α2, α3, α1 and α0 sit on one face; α4 (diagonal crossover) and α5 on the other.
- **Most confident:** core strand pairs (F52–M135, F52–I85, V50–L83, V50–V133, L80–L107, L83–L110, I82–M109), then α2/α3 packing on β1–β3.
- **Least confident:** α0/α1 placement, the 143–158 loop/hairpin, α5, and the C-terminal segment.
- **Main alternative:** strand registers shifted by one (hedged at lower rank), or α1 and α5 swapping faces, which would replace the α1–α2 and α1–β4 contacts with α1–α4 ones.

Scores are heuristic ranks from a crude geometric cartoon, not probabilities.
