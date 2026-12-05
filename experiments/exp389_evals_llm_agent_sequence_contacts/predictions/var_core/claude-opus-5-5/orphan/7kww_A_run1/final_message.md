I wrote both files and the contacts file has exactly 118 lines. The ranking comes from reasoning about the sequence pattern only; I did not check it against any structure.

- `protein_542cc3/protein_542cc3_contacts.txt`
- `protein_542cc3/protein_542cc3_script.py`

**Recognition:** I did not recognise this as a specific protein or family. None of the prediction comes from memory of a known fold; all of it comes from alternating hydrophobic patterns, turn motifs (DGK, NG, DIE, PS) and the helix's heptad pattern.

**Secondary structure:** β1 5–12, β2 16–24, β3 27–33, β4 36–44, a possible short β5 46–50, and a C-terminal α-helix 52–62.

**Topology assumed:** an antiparallel meander sheet in the order β1-β2-β3-β4(-β5). The hairpins are registered as β1/β2 with i+j=28 and β2/β3 with i+j=51 (tight NG turn). The helix packs on the hydrophobic face of the sheet, formed by F8, F10, Y18, Y20, A22, I24, V27, I29 and I31, using V54, I57 and M61.

**Confidence (scores are heuristic ranks, not probabilities):**
- **Highest:** the β2–β3 hairpin pairs (20-31, 22-29, 18-33) and the β1–β2 pairs (8-20, 10-18, 6-22).
- **Lowest:** the β3–β4 register (pairing sums of 70 and 71 are both included), the β4–β5 and β1–β5 pairings, and the exact helix-to-strand pairs.

**Main alternative:** β4 or β5 could pair with β1 instead, giving a sheet order like 4-1-2-3 or 5-1-2-3-4. That would replace the β3–β4 ladder with β1–β4 contacts and shift which strands the helix covers.
