Both files are written and the list passes the format checks (494 lines, i < j, j − i ≥ 6, no duplicates); it could not be checked against a structure here.

- `protein_4c435d/protein_4c435d_contacts.txt`
- `protein_4c435d/protein_4c435d_script.py`

**Recognition:** HAD-superfamily hydrolase of the β-phosphoglucomutase type (motifs DxDG 27–30, S153, K188, E212/D213) — fairly sure. Most of the prediction comes from memory of that fold; strand registers and facing residues come from sequence pattern. Scores are heuristic ranks, not probabilities.

**Secondary structure:**
- Core strands: β1 22–28, β2 147–153, β3 175–180, β4 207–212, β5 226–232, β6 250–254.
- Cap helices: α1 35–57, α2 66–75, α3 80–94, α4 105–125.
- Core helices: α5 134–146, α6 158–173, α7 192–201, α8 214–223, α9 236–247, plus a short C-terminal turn 255–260.

**Topology:** parallel sheet in order 3-2-1-4-5-6. α5, α6 and the C-terminus sit on one face; α7, α8 and α9 on the other. The cap is an up-down four-helix bundle inserted after β1.

**Most confident:** β1–β2 and β1–β4 pairs (25–151, 26–152, 25–210, 26–211), β4–β5 and β5–β6 ladders, and the active-site cluster (D27–K188, D27–D213, K188–E212).

**Least confident:** β2–β3 register, helix-to-sheet pairs, cap bundle pairs, terminal segments and surface salt bridges.

**Main alternative:** each strand register shifted by one (e.g. β1–β4 25–211, β4–β5 offset 20), which swaps which residues face which helix layer; the list hedges this at lower ranks.
