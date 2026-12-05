The contact list and its script are written; the file has exactly 266 unique lines, all with i < j and j − i ≥ 6.

- `protein_36765b/protein_36765b_contacts.txt`
- `protein_36765b/protein_36765b_script.py`

**Summary**

- **Recognition:** probably a TNF/C1q-like jelly-roll domain (motifs recalled from memory, e.g. "LHIL", "GQLWAE", "SFLSNG", "YQAVL"; not looked up), about 60% sure. Local hairpins come from sequence pattern; the long-range pairings come from memory of that fold. Scores are heuristic ranks, not probabilities.
- **Strands:** A 12–19, X 24–30, A′ 33–37, Y 41–45, B′ 49–54, B 58–68, C 71–80, D 85–92, E 98–103, F 104–112 (weak, possibly loop or helix), G 114–121, H 125–135.
- **Topology:** all antiparallel two-sheet sandwich. Inner sheet A′–X–A–H–C–F, outer sheet Y–B′–B–G–D–E; C packs over D and H over G.
- **Most confident:** the hairpin ladders D–E (88–102, 90–100), Y–B′ (44–51, 42–53), A–X (15–28) and X–A′ (28–35), plus 118–128 between the last two strands.
- **Least confident:** the long-range pairings C–H, D–G, A–H and B–G, whose registers could be off by one or two residues, and all F contacts.
- **Main alternative:** 114–121 is the inner-sheet strand next to C and 125–135 the outer strand next to D, with the final strand absent. That would swap the C–H and D–G pairings for C/114–121 and D/125–135, which are included only at low rank.
