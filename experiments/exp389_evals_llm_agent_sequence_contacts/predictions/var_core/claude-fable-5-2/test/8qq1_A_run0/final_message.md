The contact list is written and passes the format checks (420 lines, i < j, j − i ≥ 6, no duplicates); nothing was scored against a structure.

**Files**
- `protein_7469ad/protein_7469ad_contacts.txt`
- `protein_7469ad/protein_7469ad_script.py`

**Summary**

- **Recognition:** I recognised the family, not a specific protein: a ferredoxin-NADP⁺-reductase-like (NOX/ferric-reductase type) module, from the `HPFSIS`, `GGIGITP` and `YMCGP` motifs. I am fairly sure. The topology comes from memory of that fold; registers come from sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:**
  - FAD domain: β1 7–17, β2 22–29, β3 38–45, β4 54–59, β5 64–71, helix 74–85, β6 88–94.
  - NAD domain: βA 108–113, αA 119–127, βB 134–140, αB 146–158, βC 162–168, crossover loop 170–186, βD 187–191, αD 193–206, βE 212–216.
- **Topology:** antiparallel six-strand barrel in order 1-2-5-4-3-6, closing back on 1, with the helix capping it. Parallel Rossmann-like sheet in order C-B-A-D-E, with αA and αB on one face and the loop and αD on the other.
- **Most confident:** β1–β2 and β4–β5 hairpins (I11–L28, F56–Y67), β2–β5 core pairs (I26–F68, L28–L66, I24–V70), and β3–β6 (L42–L92).
- **Least confident:** helix–sheet pairs, the domain interface, loop 170–186, and parallel-strand registers.
- **Main alternative:** a one-residue register shift in the β1–β2 hairpin (L14 inward instead of I11/L17), which would swap those ladder pairs; likewise a βA–βD offset of 79 instead of 78 would flip which face αD covers.
