I wrote both files. The script ran and produced exactly 255 ranked pairs, and every pair has j − i ≥ 6.

- `protein_3e3875/protein_3e3875_contacts.txt`
- `protein_3e3875/protein_3e3875_script.py`

**Summary**

- **Recognition:** This is a profilin, with an SGSGS tag at the N-terminus. I'm fairly sure (about 85%) from the WxxYV start, the GxxGG motifs and the aromatic C-terminus. Mapping it onto human profilin-1 shifts residues by +3 to +6. About 70% of the prediction comes from remembering the profilin fold. The rest comes from strand and helix periodicity in this sequence.
- **Secondary structure:** α1 5–15; β1 20–26; β2 32–37; α2 43–58; β3 63–71; β4 74–81; β5 84–89 (uncertain, it may be a loop or short helix); β6 94–100; β7 103–110; α3 117–133.
- **Topology assumed:** an antiparallel sheet in the order β2-β1-β7-β6-β5-β4-β3. The N- and C-terminal helices sit antiparallel to each other on one face, forming the poly-proline pocket (W6, Y9, W34, Y128, Y134). α2 crosses the other face.
- **Confidence:** The hairpin ladders are the most reliable: β1/β2 (i+j=58), β3/β4 (145) and β6/β7 (203). So are W6–Y134 and Y9–W34. The least reliable are the β1/β7 register, everything involving β5, and the exact helix-to-sheet pairs. Scores are heuristic ranks, not probabilities.
- **Main alternative:** If 82–93 is a helix rather than β5, β4 would pair directly with β6. The β4/β5 and β5/β6 pairs would then be wrong, and α2's C-terminal contacts would shift.
