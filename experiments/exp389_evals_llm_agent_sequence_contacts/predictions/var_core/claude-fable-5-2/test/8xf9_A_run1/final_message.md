Both files are written and the list passes the format check (538 lines, all i < j, j − i ≥ 6).

- `protein_a1a09b/protein_a1a09b_contacts.txt`
- `protein_a1a09b/protein_a1a09b_script.py`

**Summary**

- **Recognition:** Class III periplasmic siderophore/haem/B12-binding protein (FhuD/BtuF/FeuA-like), fairly confident. Topology comes mostly from memory of that fold; registries and face assignments from sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:**
  - N-lobe: β0 hairpin 14–24; β1 29–33; α1 36–44; β2 48–52; α2 59–66; β3 70–73; α3 75–83; β4 85–89; α4 92–102; β5 104–108; α5 114–127.
  - Backbone helix 131–153.
  - C-lobe: βC1 158–163; βC2 170–174; αC1 179–188; αC2 205–213; βC3 219–225; αC3 232–248; βC4 250–255; C-terminal helix 264–280.
- **Topology:** N-lobe is a Rossmann-like parallel sheet, order 3-2-1-4-5, with α1/α2/α5 on one face and α3/α4 on the other. C-lobe sheet order is C2-C1-C3-C4, with C2 an antiparallel hairpin and the rest parallel.
- **Most confident:** parallel ladders β1–β2, β1–β4 (including R29–D85), β4–β5, βC1–βC3, βC3–βC4.
- **Least confident:** which sheet face each helix covers, the βC1/βC2 hairpin register, β3 membership, C-terminal helix placement.
- **Main alternative:** strand registries shifted by one residue, which flips the buried faces and moves most ladder and helix–strand pairs by ±1.
