I wrote both files. The contact file has exactly 279 lines, each `i j score`, ranked from most to least confident, with i < j and j − i ≥ 6.

- `protein_fccd57/protein_fccd57_contacts.txt`
- `protein_fccd57/protein_fccd57_script.py`

**Recognition:** I'm fairly sure (about 80%) this is a thioredoxin-fold protein of the TlpA/ResA kind. It has the CPSC active-site motif (49–52) and a cis-Pro strand starting at T115-P116. Its N-terminal stretch resembles the peroxiredoxin/TlpA consensus. Most of the strand pairing and helix placement comes from my memory of the thioredoxin fold, not from the sequence pattern. I did not look anything up.

**Secondary structure (predicted):**
- Strands: S1 18–23, S2 28–33, S3 39–46, S4 70–76, possibly S5 96–99, S6 116–122, S7 125–132.
- Helices: H1 52–65 (kinked at P57), H2 79–91, H3 103–112, H4 135–147.
- Residues 1–17 are probably disordered.

**Topology assumed:** sheet order S1–S2–S4–S3–S6–S7. S3 runs parallel to S4. S3/S6, S6/S7, S2/S4 and S1/S2 are antiparallel. H1 and H4 pack on one face of the sheet, H2 and H3 on the other. I assumed the cysteines at 49 and 52 sit next to the cis-Pro at 116.

**Confidence:** the scores are heuristic ranks, not probabilities.
- **Highest:** the S6–S7 hairpin, S3–S6 and S3–S4 pairs, and C49–P116.
- **Lowest:** the exact strand registers, which side of the sheet each helix packs on, where the N-terminal hairpin sits, and all the generic hydrophobic filler pairs near the end of the list.

**Main alternative:** S2 could pair with S7 or form a meander with S3 instead of lying next to S4. That would move the S2/S4 contacts onto the other edge of the sheet. Swapping which side H1/H4 and H2/H3 pack on would change most of the helix-to-strand pairs.
