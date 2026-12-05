Both files are written and the list checks out: 230 lines, all with i < j and j − i ≥ 6, no duplicates.

**Files**
- `protein_578de4/protein_578de4_contacts.txt`
- `protein_578de4/protein_578de4_script.py`

**Summary**

- **Recognition:** I did not recognise the protein. The C22-x3-C26 helix plus C69-x-C71 strand looks like a cysteine-stabilised α/β motif, and the overall layout is cystatin- or microbial-RNase-like. Almost all of the prediction comes from sequence pattern; memory supplies only the motif's disulfide pairing. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** N-terminal arm 4–14 (possible small hairpin), helix 20–37, β2 39–51, β3 55–66, β4 69–84, β5 87–97, β6 107–113.
- **Topology:** antiparallel meander β2-β3-β4-β5(-β6) with tight turns at 52–54, 67–68 and 85–86. The helix packs on the Cys face (C69, C71, W73, A75, I77, Y81), roughly parallel to β4. The N- and C-terminal arms cover the other face (I76, W78, V80, L89, V91, L93, V95), linked by C3–C119.
- **Most confident:** the β4–β5 ladder (78–93, 76–95, 80–91, 77–94), the β2–β3 ladder (48–59, 47–60, 45–62), and disulfides 22–69 and 26–71.
- **Least confident:** β3–β4 register, β5–β6 pairing, helix–sheet details, and all terminal-arm contacts.
- **Main alternative:** the helix runs antiparallel to β4 or covers the hydrophobic face instead. That would change the disulfide partners (C3 or C119 to C69/C71) and all helix–sheet pairs; the hairpin ladders would stay.
