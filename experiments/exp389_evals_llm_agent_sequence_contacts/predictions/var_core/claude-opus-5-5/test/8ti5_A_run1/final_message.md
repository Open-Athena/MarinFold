I wrote both files:

- `protein_3e3875/protein_3e3875_contacts.txt` (255 lines)
- `protein_3e3875/protein_3e3875_script.py`

The script ran and produced exactly 255 lines. Nothing checks the contacts against a structure, so the accuracy is unknown.

**Recognition:** I'm fairly sure (about 85%) this is a **profilin**, probably plant- or protist-like, after an SGSGS tag. Clues: the N-terminal "WxxYVDxx" motif, W34, the "HLGG…KY" segment and the C-terminal "LGDYL…Y". I took the overall fold from memory. The strand pairings and contact choices come from the sequence pattern. The scores are heuristic ranks, not probabilities.

**Secondary structure:**
- αN: 6–16
- β1: 20–27, β2: 32–38
- α2: 44–58
- β3: 63–71, β4: 74–81, β5: 84–90, β6: 93–100, β7: 103–110
- αC: 117–133

**Topology assumed:** one 7-stranded antiparallel sheet, order 2-1-7-6-5-4-3. Strands 3 to 7 run back and forth in sequence order, and the β1–β2 hairpin sits next to β7. αN and αC lie side by side, running in opposite directions, on one face of the sheet. α2 covers the other face. W6, Y9, W34, Y128 and Y134 form an aromatic cluster (the poly-proline binding site).

**Most confident:** the hairpin pairs (22–37, 25–34, 21–38, 69–76, 98–105, 86–97), then the αN–αC packing (6–134, 14–125, 10–129).

**Least confident:** where α2 and αC sit on the sheet, the β1–β7 register, and the β4–β5 register.

**Main alternative:** β2 next to β3 instead of β1 next to β7. That would remove the 20s/100s pairs and add contacts between residues 32–38 and 63–71.
