Both files are written and the list passes the format check (215 unique pairs, i < j, j − i ≥ 6, sorted by score).

- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Recognition:** I did not recognise the specific protein. The pattern (seven strands, then a C-terminal amphipathic helix) looks PH-domain-like, with moderate confidence. Strand registers come from the sequence; the long-range packing (roughly half the list) comes from memory of the PH fold.

**Secondary structure:**
- β1 5–12, β2 15–22
- loop insertion 23–47
- β3 48–55, β4 60–67
- β5 71–76, β6 79–85, β7 88–95
- helix 97–110

**Topology assumed:** all-antiparallel meander. Hairpins are β1–β2, β3–β4, β5–β6 and β6–β7; β2 pairs with β3, and β1 pairs with β7 to close the sandwich (β1–β4 sheet against β5–β7 sheet). The helix (F97, V103, F104, F107) caps the end near the β1 start, β2/β3 and β5/β6 turns.

**Most confident:** hairpin pairs L7–L20, I8–I19, T10–Y17, L54–F62, V51–F65, W75–I81, I73–I83, I83–I91, I81–V93.

**Least confident:** helix–strand pairs, cross-sandwich pairs, β2–β3 register, and anything involving the 23–47 insertion.

**Main alternative:** hairpin registers shifted by one (β6–β7 with I83–L90, β3–β4 with V51–V64), which flips which faces are buried and changes the β1–β7 and cross-sheet pairs. Alternatively, an α+β two-layer arrangement with the helix packed on the sheet face.

Scores are heuristic ranks, not calibrated probabilities.
