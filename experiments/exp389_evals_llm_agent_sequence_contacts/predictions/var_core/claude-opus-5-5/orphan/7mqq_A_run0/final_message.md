I wrote both files; the script ran and produced exactly 215 lines.

- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**
- **Recognition:** I did not recognise this protein or its family. Nothing here comes from memory of a known fold; it is all from the sequence pattern: alternating hydrophobic residues, and Pro/Gly/Asn turn signals.
- **Secondary structure (predicted):** strands β1 16–20, β2 48–55, β3 60–66, β4 72–76, β5 79–85, β6 88–95, β7 102–107. A possible extra strand at 6–12. Residues 21–47 look mostly like loops.
- **Topology assumed:** a sheet of antiparallel hairpins in sequence order (β2-β3-β4-β5-β6-β7), with tight turns at 56–59, 67–71, 77–78, 86–87 and 96–101. I added weaker contacts between same-face residues on strands two apart, as if the sheet curls or forms a sandwich. I also tried β1 pairing with β2, and with β7, at low rank.
- **Confidence:** these scores are heuristic ranks, not probabilities. I'm most confident in the hairpin pairs, for example 50–65, 51–64, 52–63, 63–75, 83–90, 90–107 and 93–104. I'm least confident in the N-terminal pairs (β1 and residues 7–40 against the sheet) and the long-range packing between strands two apart.
- **Main alternative:** the sheet could close into a barrel (β7 pairing with β2), or β6 (88–95) could be a helix packing against the sheet. Either one would remove the β5–β6–β7 ladder contacts and change which long-range pairs are right.
