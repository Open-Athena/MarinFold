I wrote both files. The ranking comes from an assumed fold, not a computed structure, and none of it has been checked against the real one.

- `protein_2afe93/protein_2afe93_contacts.txt` (327 lines)
- `protein_2afe93/protein_2afe93_script.py`

**Recognition:** I'm only moderately sure (about 50%) that this is a TIR-like domain. The motif `YVAFASEDIKFY` looks like the TIR βA strand and the loop after it. Either way I assumed a flavodoxin-like α/β fold. Most of the ranking (roughly 70%) comes from memory of that fold; the sequence pattern mainly sets where the elements and buried residues are.

**Secondary structure (predicted):**
- Strands: β1 10–15, β2 34–40, β3 69–74, β4 102–107, β5 128–135
- Helices: α1 18–31, α2 53–67, α3 86–99, α4 137–147
- Loops: 41–52 (hydrophobic patch 44–46), 108–127 (long)
- C-terminal tail 148–172, possibly a hairpin (149–153 with 159–163)

**Topology assumed:** a five-strand parallel sheet in the order 2-1-3-4-5. α1 and α4 sit on one face of the sheet, α2 and α3 on the other.

**Confidence:** I'm most confident in the side-by-side pairs between parallel strands, such as 14–38, 14–73, 72–105 and 105–133. Helix-to-sheet pairs (α1 with β1/β2, α3 with β3/β4, α4 with β5) come next. I'm least confident in contacts from the 108–127 loop and the C-terminal tail, and in the generic hydrophobic pairs used to fill the end of the list. The scores are heuristic ranks, not probabilities.

**Main alternative:** if the strand registers are off by two residues, or the helices sit on the other faces of the sheet, most helix–sheet pairs would move to the neighbouring residue. A different strand order would change most of the strand pairs.
