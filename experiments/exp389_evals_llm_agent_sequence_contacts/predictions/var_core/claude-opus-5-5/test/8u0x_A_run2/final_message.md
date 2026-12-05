I wrote the files: 353 ranked pairs, and the script that generates them deterministically. I can't score the prediction from here. The topology is a guess from the sequence pattern, so my confidence is low.

Files:
- `protein_731470/protein_731470_contacts.txt`
- `protein_731470/protein_731470_script.py`

**Summary**
- **Recognition:** I don't recognise this as a specific protein. It may be a viral or β-rich domain, but I'm not confident of that. Nothing in the prediction comes from memory of a known fold. It all comes from strand and helix periodicity and residue types. Scores are heuristic ranks, not probabilities.
- **Secondary structure (predicted):** β1 6–12, β2 19–27, β3 34–41, β4 53–60, β5 64–71, β6 73–78, β7 84–90, β8 102–108, α1 109–118, α2 120–132, β9 137–143, α3 147–158, β10 165–176, α4 178–186.
- **Topology assumed:** consecutive antiparallel hairpins: β1–β2, β2–β3, β3–β4, β4–β5, β5–β6, β6–β7 and β7–β8. I also paired β9 with β10, antiparallel. Helices α1/α2 pack on the hydrophobic face of the sheet, α3 packs against α4, and α1 against α2. Cysteines are not treated as disulfides.
- **Most confident:** the hairpin ladders β1–β2, β2–β3 and β4–β5 (for example 7–24, 11–20, 24–37, 56–68).
- **Least confident:** the helix-to-sheet pairs, the β7–β8 and β1–β8 registers, and the generic hydrophobic filler at the bottom of the list.
- **Main alternative:** a sandwich or barrel with non-local strand pairing, such as β1 with β8 or β4 with β7. That would replace many of the sequence-local hairpin pairs with long-range pairs and shift the registers.
