I wrote the two files and the list has exactly 524 lines, but treat it as a weak guess. The protein family is recognisable, but its fold isn't one I remember well, so the strand pairings are mostly inferred from the sequence pattern.

Files:
- `protein_000550/protein_000550_contacts.txt` (524 lines, `i j score`)
- `protein_000550/protein_000550_script.py`

**Summary**
- **Recognition:** I'm fairly confident (about 70%) this is the TANGO2 family (DUF833, "NRDE" proteins). It starts with Met-Cys and contains the "NRDE" motif at 25–28. I think this family has an Ntn-hydrolase-like αββα fold, but I don't remember the structure in detail. About 30% of the prediction comes from memory: the overall layout of two β-sheets packed between helices. The rest comes from the sequence pattern.
- **Secondary structure (predicted):** strands at 2–8, 18–25, 43–48, 59–65, 68–75, 117–126, 131–138, 145–149, 225–232, 238–246, 249–256 and 268–275. Helices at 88–98, 101–110, 165–181, 187–199 and 258–266.
- **Topology assumed:** neighbouring strands joined by short turns form antiparallel hairpins: 59–65/68–75, 117–126/131–138, 238–246/249–256 and 225–232/238–246. Sheet A is 18–25, 2–8, 268–275, 249–256, 238–246, 225–232. Sheet B is 43–48, 59–65, 68–75, 117–126, 131–138, 145–149. The two sheets pack face to face. The helix pairs 165–181/187–199 and 88–98/101–110 each pack against one face of a sheet.
- **Most confident:** pairs across tight hairpins, such as 121–136, 242–252 and 61–72.
- **Least confident:** helix-to-sheet and sheet-to-sheet core pairs, and the low-scoring hydrophobic filler pairs at the end of the list.
- **Main alternative:** strand 2–8 pairs parallel with 268–275, or the sheets are split differently. That would move most of the pairs between distant parts of the sequence. The hairpin contacts would stay the same.

The scores are heuristic ranks, not probabilities.
