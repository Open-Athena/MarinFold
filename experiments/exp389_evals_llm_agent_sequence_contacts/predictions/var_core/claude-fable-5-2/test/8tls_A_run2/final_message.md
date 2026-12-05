The contact list and script are written and validated: 220 lines, all with i < j and j − i ≥ 6, no duplicates, no glycine pairs.

**Files**
- `protein_fba9bc/protein_fba9bc_contacts.txt`
- `protein_fba9bc/protein_fba9bc_script.py`

**Summary**

- **Recognition:** I recognise this as a group-I truncated haemoglobin (2/2 globin). It aligns without gaps to the 116-residue Paramecium trHb as I recall it (GG 7–8, GGP 54–56, proximal His68), so I am fairly confident. About 80% of the prediction comes from memory of the globin fold; the rest is helix periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** A-stub 2–6; B 11–24; C (3-10) 25–31; E 36–53; extended pre-F 56–63; F 64–70; G 74–91; H 96–114.
- **Topology:** 2-on-2 helical sandwich. B/E cross antiparallel, G/H form an antiparallel pair, B crosses G, and F plus pre-F pack on the C-terminal half of H. The A-stub locks onto B, E and H.
- **Most confident:** the distal pocket (20–45, 45–81, 20–81, 20–41, 20–33), the B/E crossing (16–42), B/G (19–85, 16–89), the G/H ladder (85–103, 81–107, 78–110) and the proximal cluster (64–110, 78–114).
- **Least confident:** A-stub and pre-F (Tyr59) contacts, E/H contacts, surface salt bridges, and the generic ladder filler at the bottom.
- **Main alternative:** the H helix register or face shifted by one turn or about 100°. That would move the G/H ladder by ±3–4 residues and swap which H face meets G versus the A-stub and pre-F.
