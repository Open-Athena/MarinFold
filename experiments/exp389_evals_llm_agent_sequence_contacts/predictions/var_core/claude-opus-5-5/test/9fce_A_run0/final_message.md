I wrote 435 ranked contacts to the file. The list comes mainly from my memory of the methyltransferase fold, applied through a hand-built coarse geometry model. I did not use any structure-prediction or alignment tool.

**Files**
- `protein_3c5cb5/protein_3c5cb5_contacts.txt` (435 lines, `i j score`)
- `protein_3c5cb5/protein_3c5cb5_script.py`

**Summary**
- **Recognition:** I'm fairly sure (about 85%) this is a class I SAM-dependent methyltransferase. The glycine-rich SAM-binding loop LDLGAGTG (54–59), the acidic end of β2 (D78) and the FDAVV stretch (113–117) give it away. About 70% of the prediction comes from memory of that fold; the rest comes from hydrophobic-periodicity patterns in the sequence.
- **Secondary structure (predicted):**
  - N-terminal helices α0 at 17–27 and αZ at 29–45
  - β1 50–55, αA 59–69, β2 73–78, αB 80–91, β3 96–101
  - a loop at 102–112
  - β4 113–118, a short helix 119–126, αD 129–142, β5 145–151
  - an inserted region: helix 159–176, helix 179–190, and a possible strand 191–196
  - αE 197–209, β6 210–216, β7 219–225
- **Topology:** strand order 3-2-1-4-5-7-6, all parallel except β7, which runs antiparallel and forms a hairpin with β6. αZ, αA and αB sit on one face of the sheet; αD and αE sit on the other.
- **Confidence:** the scores are heuristic ranks, not probabilities. I'm most confident in the β1–β2, β1–β4, β2–β3 and β4–β5 pairs and in the β5/β7/β6 strand pairing. I'm least confident in contacts involving the N-terminal helices, the inserted region (159–196) and the polar pairs around the SAM-binding site.
- **Main alternative:** the strand pairings could be off by one residue. That would swap which residues face each side of the sheet and remove many of the helix–strand contacts. The inserted region could also be a separate lid that doesn't touch β6.
