Both files are written and checked: the contact list has exactly 230 lines in the required format (`i j score`, i < j, j − i ≥ 6).

- `protein_578de4/protein_578de4_contacts.txt`
- `protein_578de4/protein_578de4_script.py`

**Summary**

- **Recognition:** Not recognised as a specific protein. The CxxxC (22/26) and CxC (69/71) spacing resembles a cystine-knot/IL-17-like ring or a cysteine-stabilised α/β motif; about 10% comes from that memory, the rest from sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–14; helix 21–37; β2 41–51; β3 55–62; β4 69–84; β5 89–96; β6 108–113; β7 117–121.
- **Topology assumed:** Antiparallel meander β2–β3–β4–β5, with β3 pairing the N-terminal half of β4 and β5 the C-terminal half. The helix is pinned to the start of β4 by disulfides C22–C69 and C26–C71. β6/β7 form a C-terminal hairpin tied to the N-terminus by C3–C119. β1 is placed at the sheet edge beside β2.
- **Most confident:** The two ring disulfides, and the hairpin ladders β2/β3 (e.g. 48–59, 47–60) and β4/β5 (e.g. 81–91, 79–93, 77–95).
- **Least confident:** β1 placement, helix–sheet packing, β6 partners, and the C3–C119 pairing.
- **Main alternative:** A knot-like N-terminal half (finger 44–62, helix as heel) with a separate C-terminal β-domain. This would remove the β3–β4 and β1–β2 ladders; a one-residue register shift in β4/β5 is hedged in the list.
