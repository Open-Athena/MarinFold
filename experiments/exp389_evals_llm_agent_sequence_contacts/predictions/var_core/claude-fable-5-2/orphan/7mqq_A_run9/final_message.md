The contact list and script are written and the format checks pass (215 lines, all `i < j`, `j − i ≥ 6`).

**Files**
- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**

- **Recognition:** I did not recognise a specific protein. I assumed a PH-like fold (seven-strand antiparallel meander plus C-terminal helix) with low-to-moderate confidence. The hairpin contacts come from sequence pattern and turn rules; only the β1–β7 closure and helix placement come from memory of that fold.
- **Secondary structure:** β1 5–12, β2 16–22, a long irregular loop 23–47, β3 48–55, β4 60–66, β5 72–76, β6 79–85, β7 88–95, helix 96–111.
- **Topology:** all strands antiparallel, sequential neighbours paired, with β1 also pairing β7. The helix caps the end near the β1 N-terminus and β7 C-terminus.
- **Most confident:** hairpin ladders β1–β2 (K9–L20, T10–I19), β5–β6 (I73–I83, W75–I81), β6–β7 (I83–I91, I81–V93) and β3–β4 (L54–F62, V51–F65).
- **Least confident:** β2–β3 and β1–β7 registers, helix packing (F104 and F107 against L7, L94, L20), cross-sheet core pairs, and anything in 23–47.
- **Main alternative:** each hairpin shifted by one residue (β6–β7 and β3–β4 are near coin-flips), which swaps which faces pair. Alternatively a single sheet with the helix across one face, which would replace the cross-sheet pairs with helix–strand contacts.

Scores are heuristic ranks, not calibrated probabilities.
