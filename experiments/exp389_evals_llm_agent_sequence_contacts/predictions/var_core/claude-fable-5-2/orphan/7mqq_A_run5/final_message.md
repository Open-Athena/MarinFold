**Files**
- `protein_91ecfe/protein_91ecfe_contacts.txt` (215 lines, format checked)
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**

- **Recognition:** No specific protein recognised. I tentatively read it as a PH-like domain (low–moderate confidence), from a "GKRFYVF" strand followed by a C-terminal amphipathic helix. Roughly 30% of the prediction rests on memory of that fold; the rest is sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 6–12, β2 15–20, weak β3 23–27, weak β4 about 32–36, β5 49–55, β6 60–66, β7 72–76, helix 78–99. Residues 28–47 are treated as a mostly irregular loop, and 101–108 as a possible helix continuation.
- **Topology:** All-antiparallel meander. β1–β2 hairpin (turn S13–G14), β5–β6 hairpin (turn S57–G59), β6–β7, and β7 pairing back to β1 to close the sandwich. The helix caps one corner, with F85 in the conserved-Trp position.
- **Most confident:** Hairpin cross-strand pairs: I8–I19, L7–L20, T10–Y17, L54–F62, R52–V64, V51–F65, then V64/F62–W75.
- **Least confident:** Helix-to-sheet pairs, β1–β7 register, and anything involving residues 21–47 or 100–113.
- **Main alternative:** Residues 80–85 form a strand (hairpin with 72–76, pairing with β1) and the helix starts at 87. That would replace the F85/I81 helix-capping contacts with ladder pairs and shift the β5–β6 register by one (i+j = 115).
