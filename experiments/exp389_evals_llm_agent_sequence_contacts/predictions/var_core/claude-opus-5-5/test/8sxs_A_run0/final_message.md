I wrote the 239-pair ranked list and the script that generates it. The list was checked only for its line count (239); nothing scores it against a real structure, so the ranking is untested.

- `protein_417273/protein_417273_contacts.txt`
- `protein_417273/protein_417273_script.py`

**Summary**
- **Recognition:** I recognised this as a Nudix hydrolase, with moderate-to-high confidence. The Nudix-box-like stretch is G31–F55, ending in …RREAREEGGF. Most of the layout of the strands and helices comes from my memory of the Nudix α/β/α fold (MutT/MTH1-like). Burial and pairing registers come from the sequence pattern. The scores are heuristic ranks, not probabilities.
- **Secondary structure (assumed):**
  - β1: 4–10
  - β2: 15–21
  - β3: 26–29
  - Nudix loop: 30–40
  - α1: 41–54
  - β4: 56–66
  - β5: 69–79
  - loop L5: 80–94
  - β6 hairpin: 95–99 / 104–108
  - α2: 110–123
- **Topology:** β1–β2 is an antiparallel hairpin, and so is β4–β5. β1 sits parallel next to β4. α1 packs against the aromatic face of the sheet (F10, W17, Y62, F66, W71); α2 packs against the other face (V7, M18, L63, Y72, V76). β6 lies at the edge of β5.
- **Most confident:** the pairs straight across the two hairpins, e.g. 63–72, 7–18, 8–17, 59–76, 62–73.
- **Least confident:** the β1∥β4 register, the helix-to-sheet pairs (many are tied on score), β3 and β6 placement, and the guessed contacts between the metal-binding glutamates (E48, E52, E86).
- **Main alternative:** the two helices on swapped faces of the sheet, or β1 paired with β5 instead of β4. Either would replace most of the mid-ranked helix–sheet and β1–β4 contacts.
