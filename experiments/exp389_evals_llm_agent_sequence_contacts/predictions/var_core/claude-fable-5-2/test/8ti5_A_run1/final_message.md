Files (in `protein_3e3875/`):
- `protein_3e3875_contacts.txt` — 255 lines, `i j score`, no duplicates, all j − i ≥ 6
- `protein_3e3875_script.py`

**Summary**

- **Recognition:** I recognised this as a profilin (SGSG tag plus a sequence close to Acanthamoeba/plant profilins), with high confidence. About 70% of the prediction comes from memory of that fold; strand registers and faces come from the sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** N-helix 5–16; β1 19–26; β2 32–37; helix 2 42–54; irregular/short helix 55–66; β3 69–71; β4 74–80; β5 84–90; β6 93–100; β7 103–110; C-helix 117–134.
- **Topology:** One antiparallel sheet, strand order 3-4-5-6-7-1-2. The N- and C-helices pack on one face, with the aromatic poly-proline site (W6, Y9, W34, Y128, Y134) there. Helix 2 and the 55–66 region pack on the other face.
- **Most confident:** the β1–β2 hairpin (24–34, 25–33), the β6–β7 hairpin (98–105, 97–104), W6–W34, W6–Y134, Y9–Y128 and β1–β7 (25–105, 24–104).
- **Least confident:** β4/β5/β3 registers, helix 2 against the sheet, and the same-face filler pairs at the bottom of the list.
- **Main alternative:** shifting the β5–β6 register by one residue would flip the β4/β5 faces, so I77/I79/V86 would pack against helix 2 instead of the C-helix. A two-residue shift in β1–β7 would only change which alanines pair.
