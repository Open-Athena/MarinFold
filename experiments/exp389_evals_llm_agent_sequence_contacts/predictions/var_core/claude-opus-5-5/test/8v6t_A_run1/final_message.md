I wrote both files:
- `protein_2afe93/protein_2afe93_contacts.txt` (327 lines, every pair has j − i ≥ 6)
- `protein_2afe93/protein_2afe93_script.py`

**Summary**

- **Recognition:** The sequence looks like a flavodoxin-like α/β fold, most likely a nucleoside-2-deoxyribosyltransferase-like protein (TIR-like is possible). I'm moderately sure of the fold but don't know the specific protein. About 60% of the prediction comes from memory of that fold (strand order and which side each helix sits on); the rest comes from the sequence pattern.
- **Secondary structure:** β1 10–16, αA 17–31, β2 33–40, a possible short helix 41–48, αB 53–66, β3 68–73, αC 86–99, β4 101–107, a possible αD 121–128, β5 129–135, αE 137–149. The C-terminus (150–172) may form a hairpin around 158–170.
- **Topology:** A five-stranded parallel sheet in the order 2-1-3-4-5. αA and αE pack on one face; αB, αC and αD pack on the other. Strand registers line up the strands' C-terminal ends.
- **Confidence:** The scores are heuristic ranks from a rough 3D model, not probabilities. I'm most confident in the side-by-side strand pairs (e.g., 14–38, 71–105, 105–133, 12–36, 103–131). The helix-to-sheet pairs are less certain. Contacts from the C-terminal tail and the loops are guesses.
- **Main alternative:** The β3 register could be shifted by ±1–2 residues, or the two sheet faces could be swapped. Either change would move most of the helix-to-strand contacts, but the strand-pair contacts would mostly stay.
