I wrote the 230 ranked pairs to the contacts file. The topology behind them is a hand-built guess, so treat the whole list as low confidence.

**Files**
- `protein_578de4/protein_578de4_contacts.txt` (230 lines, "i j score")
- `protein_578de4/protein_578de4_script.py`

**Summary**
- **Recognition:** I did not recognise this protein or its family with any confidence. I briefly wondered about an RNase A-like fold but the sequence didn't match, so nothing comes from memory of a specific fold. Everything is from sequence patterns plus general fold rules.
- **Secondary structure (predicted):**
  - Strands: S1 3–9, S2 12–17, S3 44–50, S4 55–61, S5 89–95, S6 108–113, S7 116–121.
  - Helices: H1 roughly 27–38, which is weak. H2 70–85 is amphipathic, with W73, I76, I77, V80, Y81 and Y84 on one face.
- **Topology assumed:**
  - Hairpins: S3/S4 (turn at G53) and S6/S7 (turn at 114–115).
  - S4 runs parallel to S5 through a strand–helix–strand crossover, with H2 packed on the sheet.
  - S5 pairs antiparallel with S6, and S7 pairs antiparallel with S1.
  - Six cysteines are guessed as disulfides: C3–C119, C22–C69 and C26–C71.
- **Confidence:** These are heuristic ranks, not probabilities. I'm most confident in C3–C119 and the two hairpin ladders (S3/S4, S6/S7). The helix-to-sheet contacts and the background hydrophobic pairs are the least reliable. The C22/C26 to C69/C71 pairing could just as well be crossed (C22–C71, C26–C69); that version is in the list at lower rank.
- **Main alternative:** S4 and S5 could pair antiparallel, or H2 could pack elsewhere. Either would move the contacts listed for those strands and for the helix onto different partners. The upper part of the list would keep the hairpin and disulfide contacts.
