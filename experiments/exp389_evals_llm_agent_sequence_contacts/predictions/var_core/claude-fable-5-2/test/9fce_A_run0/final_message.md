Files:
- `protein_3c5cb5/protein_3c5cb5_contacts.txt` (435 lines, `i j score`)
- `protein_3c5cb5/protein_3c5cb5_script.py`

**Recognition:** class I (Rossmann-like) SAM-dependent methyltransferase, family level only, fairly sure (motif I `VLDLGAGTG`, acidic β2 end `VVLVD`, `FDAVVS`, `LRPGG`). The topology comes almost entirely from memory of that fold; registers and facing come from sequence periodicity. Scores are heuristic ranks, not probabilities.

**Secondary structure:**
- N-terminal helices: αY 16–27, αZ 29–44
- β1 50–54, αA 59–69, β2 73–78, αB 80–91, β3 97–101
- crossover loop 103–112, β4 113–118, αD 128–141, β5 146–152
- insertion: helix 158–175, extended 188–195
- αE 196–207, β6 210–216, β7 219–228

**Topology:** sheet order 3-2-1-4-5-7-6, all parallel except β7. αZ, αA and αB sit on one face; αD and αE on the other. αY and the insertion are treated as a lid.

**Most confident:** lateral strand pairs β1–β2, β2–β3, β1–β4, β4–β5, β5–β7, the β6–β7 hairpin, and αA/αB/αD/αE hydrophobics onto the sheet.

**Least confident:** the N-terminal lid, the 153–195 insertion and helix–helix pairs.

**Main alternative:** strand registers shifted by one residue, which flips which side chains face each other and would replace most top-ranked strand pairs; these are included at lower rank. Alternatively, 188–195 could be an extra sheet strand.
