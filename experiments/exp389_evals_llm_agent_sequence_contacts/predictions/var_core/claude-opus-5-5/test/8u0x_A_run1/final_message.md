I wrote both files. The contacts file has exactly 353 lines in the format "i j score", with i < j and j − i ≥ 6.

- `protein_731470/protein_731470_contacts.txt`
- `protein_731470/protein_731470_script.py`

**Summary**
- **Recognition:** I did not recognise this protein or its family. No part of the prediction comes from memory of a known fold. It rests only on sequence patterns: hydrophobic/polar alternation, turn motifs (G, P, D, N) and helix periodicity. The scores are heuristic ranks, not probabilities.
- **Predicted secondary structure:**
  - Strands: β1 5–12, β2 19–28, β3 34–42, β4 53–59, β5 65–70, β6 74–78, β7 85–90, β8 102–108, β9 138–146, β10 151–157, β11 164–169, β12 171–176.
  - Helices: α1 109–118, α2 120–132, α3 177–186.
- **Assumed topology:** an antiparallel β-meander. Each strand pairs with its sequence neighbour, with the register set by the turn positions. α1 and α2 form an antiparallel helical hairpin packed against the hydrophobic face of the sheet.
- **Most confident:** the hairpin pairs β1–β2, β2–β3, β4–β5 and β9–β10, for example 7–24, 20–42, 26–36, 59–65 and 140–157. These fill the top L/5.
- **Least confident:**
  - Pairings across long loops: β3–β4, β7–β8, β8–β9 and β1–β8.
  - The helix-to-sheet contacts and generic hydrophobic filler pairs, which make up most of the list beyond rank L. These are close to guesses.
- **Main alternative:** the N-terminal strands could form a β-sandwich or barrel, with non-local pairings such as β1–β8 or β4–β9 instead of a pure meander. That would replace most of the medium-confidence long-loop pairs. The hairpin contacts would mostly stay the same.
