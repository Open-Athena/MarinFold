I wrote the 524-pair list. The topology behind it is mostly a guess, so expect low accuracy beyond the hairpin contacts at the top.

**Files**
- `protein_000550/protein_000550_contacts.txt` (524 lines, "i j score")
- `protein_000550/protein_000550_script.py`

**Summary**
- **Recognition:** The N-terminal Cys at position 2 and the "AANRDE" motif (residues 22–27) suggest the TANGO2/DUF833 family, which I believe has an Ntn-hydrolase-like αββα fold. I'm moderately sure of the family, but I don't remember the structure in detail. About 30% of the prediction comes from that fold memory (antiparallel sheets with helices packed on them). The rest comes from the sequence pattern.
- **Secondary structure (predicted):** β1 2–8, β2 17–24, β4 60–66, β5 68–75, β6 90–97, α1 100–112, β7 114–122, β8 131–137, α2 162–180, α3 183–200, β11 221–229, β12 237–245, β13 249–255, β14 266–274. The labels skip β3 and β9–β10: segments at 44–48, 145–149 and 214–218 were too uncertain to use.
- **Topology:** All strands are antiparallel except β5–β1, which I made parallel at low confidence. Hairpins: β1–β2, β4–β5, β7–β8, β11–β12–β13–β14 (a meander). The links between sheets (β2–β4, β8–β11, β6–β7) are guesses. α2 and α3 form an antiparallel helix pair packed against the sheet.
- **Most confident:** the hairpin pairs (4–22, 5–21, 62–73, 242–252, 224–242, 119–134). **Least confident:** the helix-to-strand core pairs and the hydrophobic filler at the end of the list.
- **Main alternative:** a different order of strands between the sheets, for example β1 pairing with β4 or β12 instead of β2. That would replace most of the long-range sheet contacts, but the hairpin contacts would stay.
- Scores are heuristic ranks, not probabilities.
