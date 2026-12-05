I wrote both files:
- `protein_417273/protein_417273/protein_417273_contacts.txt` (239 lines, `i j score`)
- `protein_417273/protein_417273/protein_417273_script.py`

**Recognition:** This looks like a Nudix hydrolase. The evidence is the Nudix box (REARE EGG around residues 47–55), a "GWILPKGG" loop before it, and a C-terminal amphipathic helix. I'm moderately sure of the family (about 70%). My memory of the Nudix fold is too vague to fix the strand order, so most of the ranking comes from sequence periodicity and hairpin geometry; maybe a quarter comes from the fold itself. The scores are heuristic ranks, not probabilities.

**Secondary structure (predicted):** β1 4–10, β2 15–20, β3 26–29, short strand 33–36, Nudix helix α1 40–53, β4 55–63, β5 68–78, β6 94–99, C-terminal helix α2 110–124.

**Topology assumed:** antiparallel sheet in the order β4–β5–β1–β2–β3, with β6 at the β4 edge. α1 (W41, C44, V45) packs on one face of the sheet and α2 (M115, L116, L119, A122) on the other.

**Most confident:** the β4–β5 hairpin (62–69, 60–71, 55–76), the β1–β2 hairpin (8–17, 7–18) and the β2–β3 ladder.

**Least confident:** which helix sits on which face, the β1–β5 pairing, the β6 placement, and the salt bridges.

**Main alternative:** β2 pairs with β5 instead of β1 (included at lower rank), or the two helices swap faces. Either change would reassign most of the long-range helix–sheet contacts.
