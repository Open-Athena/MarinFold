**Files** (in `protein_7469ad/`)
- `protein_7469ad_contacts.txt` — 420 lines, format-checked
- `protein_7469ad_script.py`

**Summary**

- **Recognition:** Ferredoxin-NADP-reductase-like / NOX-type dehydrogenase domain (motifs HPFS, GGIGITP, CGP, C-terminal aromatic). I'm fairly sure of the family, not of a specific protein. About 80% of the prediction is fold memory; registers come from sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:**
  - FAD barrel: β1 7–17, β2 21–28, β3 38–45, β4 49–59, β5 64–72, helix 76–84, β6 89–96.
  - NAD domain: β1 107–112, α1 117–127, β2 134–140, α2 144–158, β3 162–168, α3 174–182, β4 186–191, α4 193–207, β5 211–216.
- **Topology:** Antiparallel six-strand barrel, order 1-2-5-4-3-6, with the helix capping β3/β4. Then a parallel sheet, order 3-2-1-4-5, with α1/α2 on one face and α3/α4 on the other.
- **Most confident:** β4–β5 and β3–β4 hairpin pairs (56–67, 39–56, 55–68), then parallel ladders Nβ4–Nβ5, Nβ1–Nβ4 and Nβ2–Nβ3.
- **Least confident:** β1–β6 barrel closure, the β1–β2 register (probable bulge), helix–sheet packing, and interdomain/linker pairs.
- **Alternative:** Barrel order 1-2-3-6-5-4 would replace the β2–β5 and β3–β4 ladders with β2–β3, β5–β6 and β1–β4. One-residue register shifts in the parallel sheet would change which strand residues each helix contacts.
