The contact list and script are written and pass the format checks (353 unique lines, i < j, j − i ≥ 6).

**Files**
- `protein_731470/protein_731470_contacts.txt`
- `protein_731470/protein_731470_script.py`

**Summary**
- **Recognition:** I did not recognise the protein or its family. Nothing comes from fold memory; the prediction is sequence pattern only, and scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 4–12, β2 19–28, β3 32–41, β4 53–60, β5 64–70, β6 83–90, β7 95–100, helix A 102–118, helix B 120–132, β8 137–142, helix C 145–156, β9 163–168, β10 171–176, helix D 178–186.
- **Topology:** N-terminal antiparallel meander β1-β2-β3-β4-β5(-β6-β7) with one hydrophobic face (L7/F9/L11, I20/I24/L26, C35/Y37, V55/C57/L59). Helices A/B form an antiparallel hairpin packing on the sheet. β8-helix C-β9 is a parallel βαβ unit, with β9-β10 an antiparallel hairpin.
- **Most confident:** tight-hairpin ladders β2-β3 (e.g. 24–35, 22–37), β4-β5 (55–68, 57–66) and β9-β10 (165–174).
- **Least confident:** β5-β6, β6-β7 and β8-β9 registers, all helix–sheet packing, and the generic hydrophobic filler in the tail.
- **Main alternative:** β1 pairing with residues 14–21 through a tight S12–G13 turn, and/or hairpin registers shifted by one residue. A one-residue shift flips the side-chain faces and would invalidate that ladder's pairs; alternative registers are included at lower rank.
