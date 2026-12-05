The contact list is written and passes the format checks: 215 lines, all with i < j and j − i ≥ 6.

- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**

- **Recognition:** I did not recognise the protein or its family. PH-like or PilZ-like small barrels are only loose analogies, so essentially all of the prediction comes from sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** strands A 6–12, B 15–27, C 48–56, D 61–67, E 72–76, F 79–86; 28–47 is a loop; a C-terminal amphipathic helix runs 88–110.
- **Topology:** an all-antiparallel meander A-B-C-D-E-F with tight hairpins A-B (turn S13–G14), C-D (S58–G59) and E-F (P77–H78). The helix folds back over F/E and crosses the sheet.
- **Most confident:** hairpin ladder pairs such as 7–20, 8–19, 10–17, 54–63, 52–65, 55–62, 74–81 and 73–83. Each hairpin's register could be off by one, so the alternative registers are interleaved just below.
- **Least confident:** the B–C register, A–F barrel closure, and all helix–sheet pairs.
- **Main alternative:** residues 89–97 form a seventh strand hairpinned to F, with a short helix 99–110 (PH-like sandwich). This would replace the helix–sheet contacts with an F–G ladder (81–93, 83–91) and A–G pairs; these are included at mid rank.
