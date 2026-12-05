Both files are written; the list has exactly 420 lines, all with i < j and j − i ≥ 6.

- `protein_7469ad/protein_7469ad_contacts.txt`
- `protein_7469ad/protein_7469ad_script.py`

**Summary**

- **Recognition:** ferredoxin-NADP-reductase-like dehydrogenase domain of a NOX/ferric-reductase-type enzyme (motifs HPFSIS, GGIGITP, MCGP, C-terminal aromatic). Fairly sure of the family; topology comes from memory of that fold, registers from sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:**
  - FAD domain: β1 3–17 (kinked), β2 21–29, β3 38–46, β4 49–59, β5 64–72, helix 76–85, β6 89–96.
  - NAD domain: β1 108–113, helix 118–127, β2 133–140, helix 144–158, β3 161–168, crossover 170–185, β4 186–191, helix 194–206, β5 211–215.
- **Topology:** FAD domain is a six-stranded antiparallel Greek-key barrel, order 1-2-5-4-3-6-1, with the helix capping one end. NAD domain is a parallel sheet, order 3-2-1-4-5, with helices on both faces.
- **Most confident:** hairpin ladders β1–β2 (e.g. 16–23, 15–24, 11–28) and β4–β5 (56–67), then β2–β5 (23–71, 24–70) and β3–β6.
- **Least confident:** parallel-sheet registers (±1), helix–strand packing, interdomain and C-terminal aromatic contacts.
- **Alternative:** barrel order 1-2-3-6-5-4, replacing the β2–β5, β3–β4 and β1–β6 ladders with β2–β3, β5–β6 and β1–β4; β1–β2, β4–β5 and β3–β6 survive.
