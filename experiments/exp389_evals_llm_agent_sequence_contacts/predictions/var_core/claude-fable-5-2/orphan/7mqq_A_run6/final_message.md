Files (format checked: 215 unique lines, i < j, j − i ≥ 6, sorted by score):
- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Recognition:** I did not recognise the specific protein. I guessed a PH-like sandwich (seven strands plus a C-terminal amphipathic helix) with low confidence; roughly 30% of the prediction rests on that fold memory, the rest on sequence periodicity. Scores are heuristic ranks, not probabilities.

**Secondary structure:** β1 5–12, β2 15–22, long loop 23–47 (treated as disordered), β3 48–55, β4 60–67, β5 71–76, β6 79–86, β7 88–97, helix 99–111.

**Topology:** all antiparallel, sheet order 5-6-7-1-2-3-4 folded at β1. Faces with I8/T10/W12, Y17/I19, I81/I83/F85 and Y89/I91/V93/F97 are buried. The helix (V103, F104, F107) caps L7/L20/L90/L94.

**Most confident:** hairpin ladders β1/β2 (L7–L20, I8–I19, T10–I19), β5/β6 (I73–I81), β6/β7 (I83–I91, I81–V93) and β3/β4 (L54–F62).

**Least confident:** β2/β3 and β1/β7 registers, cross-sheet core pairs, helix docking, and anything in loop 23–47. Only 2 of the top 23 pairs are ≥24 apart, so the top is mostly hairpin contacts.

**Main alternative:** residues 78–98 form a helix rather than β6/β7, giving a small α+β fold; that would remove the β6/β7 and β1/β7 ladders. One-residue register shifts in β3/β4 or β6/β7 would swap which faces pair.
