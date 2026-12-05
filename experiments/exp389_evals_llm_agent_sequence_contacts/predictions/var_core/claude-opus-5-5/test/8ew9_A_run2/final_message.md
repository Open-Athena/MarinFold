I wrote both files:
- `protein_116a9d/protein_116a9d_contacts.txt` (471 lines, `i j score`)
- `protein_116a9d/protein_116a9d_script.py`

The format is enforced in the script (i < j, j − i ≥ 6). I have no way to check the predictions themselves against a structure.

**Recognition:** I didn't recognise this protein or its family; it may be a viral or non-structural protein, but I'm not confident. None of the prediction comes from memory of a known fold. All of it comes from sequence patterns: hydrophobic periodicity, turn motifs and residue-size weighting. The scores are heuristic ranks, not probabilities.

**Secondary structure assumed:** residues 1–30 are disordered. Strands: S1 35–40, S2 44–53, S3 57–62, S4 134–140, S5 143–148, S6 175–181, S7 183–189, S8 194–200, S9 204–212. Helices: 64–84, 97–104, 109–118, 157–174, 215–229 and 235–247.

**Topology:** two antiparallel sheets.
- An N-terminal meander S1–S2–S3, with the 64–84 helix packed on one face.
- A C-terminal sheet ordered S4–S5–S6–S7–S8–S9. S7/S8 and S8/S9 are antiparallel; S5/S6 is parallel (a strand–helix–strand unit), with the 157–174 helix on one face. The C-terminal helix pair 215–247 forms an antiparallel hairpin on the other face.

**Confidence:** the highest-ranked pairs are the hairpin ladders S6/S7, S8/S9 and S2/S3, and the contacts between the last two helices. The least certain are the helix-to-sheet pairs, the parallel S5/S6 pairing and the background hydrophobic pairs.

**Main alternative:** the two halves may form a single sheet, with S3 pairing to S9 or S4. That would add long-range N-to-C contacts and change which face each helix packs against. The S1/S2 and S4/S5 pairing offsets are also uncertain, so I hedged between two offsets for each.
