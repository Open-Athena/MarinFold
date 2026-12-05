I wrote both files. The contact list has exactly 538 lines in the required `i j score` format.

- `protein_a1a09b/protein_a1a09b_contacts.txt`
- `protein_a1a09b/protein_a1a09b_script.py`

**Summary**
- **Recognition:** I'm fairly confident (about 75%) this is a class III periplasmic binding protein of the FhuD/FecB type (an iron-siderophore ABC transporter binding protein). I didn't recognise the exact protein. About half the prediction comes from memory of this fold (two α/β domains joined by a long helix); the rest comes from sequence periodicity. The scores are heuristic ranks, not probabilities.
- **Secondary structure:** residues 1–27 are a disordered linker.
  - N-domain strands 29–33, 47–52, 85–90 and 104–108; helices 35–45, 59–71, 74–82, 92–103 and 113–128.
  - Linking helix 130–155.
  - C-domain strands 158–163, 170–174, 196–201, 219–224, 250–255 and 257–262; helices 180–191, 202–213, 232–243 and 264–280.
- **Topology:** the N-domain has a parallel sheet in the order 2-1-3-4. The C-domain has a parallel core 158–163, 219–224, 250–255, plus a hairpin from 170–174 back to 158–163, with 196–201 parallel to 170–174. Helices pack on the sheet faces.
- **Most confident:** pairs across parallel strands, such as 30–48, 31–87, 87–106, 160–221 and 221–252.
- **Least confident:** helix–strand and helix–helix pairs (I couldn't tell which face each helix sits on), the C-domain hairpins, and contacts between the two domains (barely covered).
- **Alternative:** a 3-2-1-4 Rossmann order, or 196–201 as a central C-domain strand, would move most strand-pair contacts outside 29–33 and 158–163.
