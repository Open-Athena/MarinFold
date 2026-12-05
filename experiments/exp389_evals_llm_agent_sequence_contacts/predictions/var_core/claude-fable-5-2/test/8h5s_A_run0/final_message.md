The contact list is written and passes the format checks (494 lines, i < j, j − i ≥ 6); nothing was scored against a structure.

**Files** (under the run directory)
- `protein_4c435d/protein_4c435d_contacts.txt`
- `protein_4c435d/protein_4c435d_script.py`

**Summary**
- **Recognition:** HAD-superfamily hydrolase of the β-phosphoglucomutase type (motifs DxDG-TDT, VVSSS, GKPAPD, FEDA); fairly confident. Topology and active-site pairs come from memory of that fold; registers and helix facing come from sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:**
  - Strands: β1 21–27, β2 147–153, β3 170–176, β4 207–213, β5 226–231, β6 250–254.
  - Cap helices: 36–57, 68–76, 79–95, 105–117.
  - Core helices: 118–126, 134–146, 156–167, 190–202, 214–224, 236–247.
- **Topology:** Rossmann-like parallel sheet, order 6-5-4-1-2-3. Helices 134–146 and 156–167 sit on one face, 190–202, 214–224 and 236–247 on the other. The cap is an up-down four-helix bundle inserted after β1.
- **Most confident:** catalytic pairs D27–K188, D27–D213, D27–S153, D29–T35, and in-register β1–β2, β1–β4, β4–β5 pairs (e.g. 25–211, 25–151, 26–152, 211–230).
- **Least confident:** β3 and β6 registers, cap helix pairings, helix–sheet pairs, and 118–126 placement.
- **Main alternative:** strand registers shifted by one residue, which would swap which side chains share a face and invalidate most sheet and helix–sheet pairs. A different cap bundle pairing would change only the cap contacts.
