I wrote the ranked list of 435 contacts, along with the script that produced it:

- `protein_3c5cb5/protein_3c5cb5_contacts.txt`
- `protein_3c5cb5/protein_3c5cb5_script.py`

**Recognition:** I'm fairly sure (about 80%) this is a class I SAM-dependent methyltransferase with a Rossmann-like fold. The clues are motif I (VLDLGAGTG at 51–59), the acidic residue ending β2 (D78) and the β4 segment FDAVVS. I didn't identify a specific protein. Most of the ranking, roughly 70%, comes from remembering this fold; I placed strands and helices from sequence patterns.

**Secondary structure (assumed):** N-terminal helices 17–27 and 29–45; β1 50–55; αA 59–69; β2 73–78; αB 80–90; β3 97–102; β4 113–118; a loop 119–127; αD 130–142; β5 145–151; αE 158–176 and 179–189; possible strand 190–196; helix 197–208; β6 210–216; β7 219–226.

**Topology:** One parallel sheet ordered 3-2-1-4-5-7-6, with β7 antiparallel and forming a hairpin with β6. αA and αB sit on one face of the sheet, and αD and αE on the other.

**Most confident:** pairings between strands β1 and β2, β1 and β4, β4 and β5, and β2 and β3, then where αA, αB and αD pack onto the sheet.

**Least confident:** the N-terminal helices, the 179–208 region, the C-terminal hairpin and the low-score hydrophobic filler pairs.

**Main alternative:** 190–196 could be the real β6, with 197–217 an insertion. In that case the β5–β7 and β6–β7 contacts near the C-terminus would move.
