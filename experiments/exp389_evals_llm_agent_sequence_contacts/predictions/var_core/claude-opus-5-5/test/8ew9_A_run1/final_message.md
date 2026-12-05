I wrote the files:

- `protein_116a9d/protein_116a9d_contacts.txt` (471 lines, in the format `i j score`)
- `protein_116a9d/protein_116a9d_script.py`

I checked that the script runs and writes 471 lines. I have not checked how accurate the predictions are.

**Summary**

- **Recognition:** I did not recognise this protein or its family. It may be a longin- or profilin-like α/β domain, but I'm not confident. Almost nothing comes from memory of a specific fold; the prediction rests on sequence patterns. The scores are heuristic ranks, not probabilities.
- **Secondary structure (predicted):**
  - Strands: β0 12–20 (uncertain), β1 33–40, β2 44–52, β3 57–63, β4 68–73, β5 121–125, β6 134–139, β7 183–188, β8 193–199, β9 205–212.
  - Helices: α1 75–86, α2 96–104, α3 110–118, α4 156–175, α5 215–229, α6 234–248.
  - Residues 1–11, 87–95 and 148–155 are probably disordered, so I down-weighted them.
- **Topology assumed:**
  - β1–β4 form an antiparallel meander. I chose the strand registers (i+j = 85, 109, 131) so the hydrophobic faces line up.
  - A C-terminal antiparallel β7–β8–β9 sheet, with β6 running parallel to β9.
  - α5 and α6 form an antiparallel helix hairpin, with α4 packing against it.
  - α1 and α3 cover the other face of the N-terminal sheet.
- **Confidence:**
  - Highest: pairs within the hairpins (33–52, 50–59, 39–46, 59–72), the α5/α6 hairpin (221–244, 225–241, 217–247) and β7/β8 (184–198, 186–196).
  - Lowest: helix-to-sheet packing, pairs involving β0, β5 and β6, and the generic hydrophobic filler near the end of the list.
- **Main alternative:** all strands form one mixed sheet, with the C-terminal strands joining β1 or β4 at the edge. That would replace my two-sheet contacts between the halves with specific strand pairs, and change which helices sit over which face.
