I wrote the ranked list of 384 pairs and the script that produced it. The file has the required 384 lines in "i j score" format, with i < j and j − i ≥ 6. I have no way to check the predictions against the real structure, so their accuracy is unknown.

Files:
- `protein_fef4d8/protein_fef4d8_contacts.txt`
- `protein_fef4d8/protein_fef4d8_script.py`

**Summary**
- **Recognition:** The motif "LCVGFNGGKDCTALLHL" and the "PxxxWT…DVW" stretch look like a PAPS-reductase-like domain (adenine-nucleotide-α-hydrolase fold), probably a FAD synthetase. I'm fairly sure of the family (~70%) but don't remember this structure in detail. Roughly half the prediction comes from remembering the fold (strand order and helix sides); residue registers come from the sequence pattern.
- **Secondary structure:** helices 6–20 and 24–44; β1 47–52 (followed by the P-loop 52–57); α1 57–72; β2 80–86; α2 92–106; β3 107–113; α3 115–127; β4 130–136; loop 137–158; β5 159–165; α4 170–183; β6 185–189 (tentative).
- **Assumed topology:** one all-parallel sheet ordered β3-β2-β1-β4-β5. α1 and α2 sit on one face of the sheet; α3 and α4 sit on the other. The N-terminal helices pack beside α2/α3. β6 runs antiparallel next to β5.
- **Most confident:** the β1–β2, β2–β3, β1–β4 and β4–β5 strand-pairing contacts (for example 48–82, 50–84, 82–109 and 50–134).
- **Least confident:** the N-terminal helix contacts, the 137–158 loop, a possible cysteine site (145/148/186), and β6.
- **Main alternative:** strand registers shifted by one residue, or the helices placed on the opposite faces. That would move the helix–strand contacts to the other residue in each alternating pair.

The scores are heuristic ranks, not calibrated probabilities.
