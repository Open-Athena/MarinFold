Both files are written, and the list passes the format checks (570 unique pairs, i < j, j − i ≥ 6, sorted by score).

- `protein_025123/protein_025123_contacts.txt`
- `protein_025123/protein_025123_script.py`

**Summary**

- **Recognition:** I read this as a methylenetetrahydrofolate reductase (MetF-like) TIM barrel, from motifs recalled from E. coli MetF (`IALQLVPP`, `GMTQLLYS`, `LLSFGFVP`); moderately sure. The fold, strand order and some in/out parities come from memory; registers and helix phases come from sequence patterns. Scores are heuristic ensemble ranks, not probabilities.
- **Secondary structure:**
  - Strands: β1 4–11, β2 44–50, β3 84–90, β4 115–120, β5 150–155, β6 175–181, β7 200–206, β8 268–275.
  - Helices: α1 22–39, α2 66–78, α3 96–110, α4 134–145, α5 157–170, α6 182–195, α7 209–223, α7b 228–241, α7c 245–262, α8 283–296.
- **Topology:** closed parallel (βα)8 barrel, strand order 1→8 with β8 pairing β1; each helix sits outside between its strand and the next. α7 and α7c flank β7/β8, with α7b behind them.
- **Most confident:** adjacent-strand pairs β6–β7, β7–β8, β8–β1, β1–β2 (e.g. 175–200, 177–202, 9–273, 9–47).
- **Least confident:** helix–helix pairs, anything involving α7b, and β3/β5 registers.
- **Main alternative:** one-residue parity shifts of β3, β5 or β8, which would move every lateral pair with their neighbours by one. The ensemble hedges this at lower rank.
