I wrote the ranked list of 215 contacts and the script that generates it.

**Files**
- `protein_91ecfe/protein_91ecfe_contacts.txt` (215 lines, "i j score")
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**
- **Recognition:** I did not recognise this as a specific protein or family. The prediction comes almost entirely from sequence patterns (which positions alternate hydrophobic and polar, where the turn motifs sit). The only knowledge I used is the general idea of a β-meander sheet with one helix packed on it. The scores are heuristic ranks, not probabilities.
- **Secondary structure (predicted):**
  - Strands: S1 15–21, S2 48–55, S3 60–66, S4 71–76, S5 80–86, S6 89–95.
  - Helix: H 97–112.
  - Residues 1–14 and 22–47 are treated as loops or coil.
- **Topology:** S2–S3–S4–S5–S6 form an antiparallel meander joined by short hairpins. I assumed these register sums (i + j constant): S2/S3 = 116, S3/S4 = 137, S4/S5 = 156, S5/S6 = 175. S1 is a weak antiparallel partner of S2. The helix packs on the hydrophobic face of the sheet (50/54, 62/64, 73/75, 81/83/85, 90/92/94). The N-terminal segment covers the other face (49/51, 63/65, 74, 89/91/93).
- **Confidence:** I am most confident in the cross-strand pairs within the S3–S6 hairpins, such as 62–75, 75–81, 73–83, 81–94 and 64–73. I am least confident in contacts involving S1 and the N-terminal segment, and in the exact helix-to-sheet pairings.
- **Main alternative:** Residues 89–112 could be a single long helix rather than strand S6 followed by a helix. That would remove the S5/S6 ladder and turn those pairs into helix-to-S5 packing contacts. The S2/S3 register could also be off by one (sum 115 instead of 116).
