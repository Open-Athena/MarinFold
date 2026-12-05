I wrote both files. The contact list has 266 ranked lines.

- `protein_8dd5eb/protein_8dd5eb_contacts.txt`
- `protein_8dd5eb/protein_8dd5eb_script.py`

**Recognition:** I didn't recognise this as a specific protein or family. It looks like a beta-rich, N/K/Y-rich protein, possibly from Plasmodium, but I'm not confident of that. Nothing in the prediction comes from memory of a known fold. It's built only from the sequence pattern plus a toy sheet geometry. The scores are heuristic ranks, not probabilities.

**Secondary structure (predicted):**
- Residues 1–11 are a disordered tag.
- Strands: β1 12–17, β2 23–29, β3 33–39, β4 49–55, β5 63–69, β6 74–81, β7 97–102, β8 109–115, β9 118–124, β10 131–136.
- Helix: α 83–94.

**Topology assumed:** a beta sandwich.
- Sheet 1 is an antiparallel meander, β1 through β6 in order.
- Sheet 2 is an antiparallel meander, β7 through β10.
- Strand pairings were chosen so the hydrophobic residues face the core. Sheet 2 sits over β3–β6, with β7 above β6.
- The helix packs over β1 and β2.

**Confidence:** I'm most confident in the hairpin ladder pairs, such as 37–51, 15–26, 13–28, 69–75, 53–67, 119–135 and 101–110. I'm least confident in the contacts between the two sheets and with the helix (about 36 pairs), because how the sheets line up is a guess.

**Main alternative:** the strands may form one large curved sheet or barrel, with β1 pairing β10, or the sheets may be arranged differently (for example a jelly roll instead of meanders). The hairpin contacts would mostly survive that. Nearly all the long-range contacts between sheets would change.
