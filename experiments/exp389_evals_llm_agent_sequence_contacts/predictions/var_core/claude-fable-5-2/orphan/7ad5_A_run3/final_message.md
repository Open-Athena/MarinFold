The contact list and script are written and checked: 230 lines, no duplicate pairs, all with j − i ≥ 6.

**Files**
- `protein_578de4/protein_578de4_contacts.txt`
- `protein_578de4/protein_578de4_script.py`

**Summary**
- **Recognition:** Not recognised as a specific protein. It loosely resembles an RNase-T1-like or cystatin-like α+β fold (weak guess). I did recognise the cysteine-stabilised helix/strand pattern: CxxxC (22, 26) on a helix and CxC (69, 71) on a strand. About 20% comes from fold memory; the rest is sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–14, helix 17–37, β2 41–51, β3 55–62, β4 68–84, β5 88–96, β6 108–113, tail 114–121.
- **Topology:** Antiparallel meander β2-β3-β4-β5(-β6). The helix packs on the β4 face carrying C69/C71/W73. β1 and β6 are assumed to cover the opposite face, tied by C3–C119.
- **Most confident:** 22–69, 26–71, 3–119, 22–71, 26–69; then hairpin pairs β4/β5 (81–91, 77–95, 79–93) and β2/β3 (48–59, 47–60), β3/β4 (56–77, 60–73), and I29–W73.
- **Least confident:** β1 and β6 placement, the β5–β6 register, and helix contacts beyond the cysteines.
- **Main alternative:** The β4–β5 register shifted by one (84:89 rather than 84:88), which puts β5's hydrophobic face (L89, V91, L93, V95) on the side away from the helix, towards β1/β6. That would change the hairpin pairs and the helix–β5 contacts.
