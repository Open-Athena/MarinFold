I wrote the ranked list of 327 pairs and the script that generated it. The script ran cleanly and the file has exactly 327 lines, all with j − i ≥ 6. I have not checked any contacts against a structure.

**Recognition:** I did not identify a specific protein. The order of hydrophobic and polar segments looks like a flavodoxin-like α/β fold: five parallel strands in a sheet with helices on both faces, like CheY, TIR domains or nucleoside 2-deoxyribosyltransferase. I'm moderately sure of that, about 60%. The topology comes from memory of that fold; the element boundaries and which face each residue points to come from the sequence.

**Secondary structure:** strands β1 10–16, β2 34–40, β3 69–74, β4 102–108, β5 129–135. Helices α1 17–32, α2 53–67, α3 86–99, a short α4 121–128, and α5 137–147. Residues 41–52 and 148–172 are left as coils; I didn't model them in 3D.

**Topology:** the strand order is 2‑1‑3‑4‑5, all parallel, with the ends lined up (14↔38↔72↔105↔133). α1 and α5 sit on one face of the sheet; α2, α3 and α4 sit on the other. I built a rough 3D model from this and ranked pairs by side-chain distance and residue size. The scores are heuristic ranks, not probabilities.

**Confidence:** the highest-ranked pairs are between neighbouring strands (14‑38, 14‑72, 72‑105, 12‑36, 105‑133, 70‑103). Helix-to-sheet contacts are less certain. The guesses for the 41–52 loop and the C-terminal hairpin (149–164) are the weakest.

**Main alternative:** I guessed which side of the sheet each helix group covers; the evidence was about 50/50. If it's the other way round, the 1-residue register of most helix-to-sheet contacts shifts, but the strand-to-strand pairs stay the same.

Files are in `protein_2afe93/`:
- protein_2afe93_contacts.txt
- protein_2afe93_script.py
