I wrote both files. The ranking comes from a heuristic model and was not checked against any structure.

- `protein_025123/protein_025123_contacts.txt` (570 lines in the format `i j score`)
- `protein_025123/protein_025123_script.py`

**Summary**

- **Recognition:** I did not identify this as a specific known protein. Strands and helices alternate along the chain, which looks like a (β/α) TIM-barrel. I'm only moderately sure (about 40%). The barrel layout is my assumption from general knowledge of that fold; nothing is recalled from a specific structure.
- **Secondary structure (predicted):** strands at 3–10, 44–50, 69–77, 114–119, 150–155, 162–168, 200–207 and 268–275. Helices at 22–38, 86–95, 98–110, 134–145, 176–193, 210–222, 228–243, 246–261 and 283–296.
- **Topology assumed:** eight parallel strands in sequence order, with strand 8 pairing back to strand 1 to close the barrel. I lined up the strands' C-terminal ends. Each helix packs on the outside of the barrel against the strand before it and the strand after it. Strands 5 and 6 have no helix between them, so I also allowed weak antiparallel hairpin pairs between them.
- **Confidence:** I trust the pairs between neighbouring strands most, such as 50–77, 115–151, 10–50 and 202–270. I trust the helix-to-strand and helix-to-helix pairs least, and the pairs of polar residues at the presumed active site even less.
- **Main alternative:** a Rossmann-like or flavodoxin-like open sheet. Strand order would then not follow the sequence, the strand 8–strand 1 closure would be lost, and helices would cover both faces of the sheet. Most of the pairs between strands would change.

All scores are relative ranks, not probabilities.
