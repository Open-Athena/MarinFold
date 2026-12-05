**Files**
- `protein_578de4/protein_578de4_contacts.txt` (230 lines, format checked)
- `protein_578de4/protein_578de4_script.py`

**Summary**

- **Recognition:** I did not recognise the protein. The only fold memory used is the cysteine-stabilised α/β motif (helix CxxxC bonded to strand CxC); the rest comes from sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 4–15; helix 21–30 (31–40 loop); β2 41–51; β3 55–62; β4 69–84; β5 88–96; β6 107–113; β7 117–120.
- **Topology assumed:** antiparallel meander β2–β3–β4–β5, with turns at G53–N54 and D85–N87. The helix packs on the cysteine face of β4/β3. Disulfides are C22–C69, C26–C71 and C3–C119 (linking the termini). β6–β7 form a hairpin covering the other face with β1.
- **Most confident:** the three disulfides and the β2/β3 ladder (48–59, 47–60, 46–61, 49–58, 50–57).
- **Least confident:** β1 placement, β5/β6 and β3/β4 pairing, and generic core-packing pairs.
- **Main alternative:** the β4/β5 register is ambiguous between i+j=173 and 172, so both are interleaved near the top; picking one would promote its eight pairs and drop the other's. A different disulfide pairing (e.g. C3 to C22/C26) would drop the helix–β4 contacts and move β1.
