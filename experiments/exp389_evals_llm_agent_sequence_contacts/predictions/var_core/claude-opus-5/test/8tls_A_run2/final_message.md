Files written:

- `protein_fba9bc/protein_fba9bc_contacts.txt` (220 ranked pairs)
- `protein_fba9bc/protein_fba9bc_script.py`

**Summary**

I recognised this as a **group-I truncated (2/2) haemoglobin** — the cyanoglobin/trHbN family (Synechocystis GlbN, *M. tuberculosis* trHbN). Confidence is high for the family (the two Gly-Gly hinges "SLYERL**GG**" and "**GG**PQDYTGKSM**PEAH**RSM" fall on the same sequence positions as in GlbN, giving a near-gapless alignment), low for any specific PDB entry. Roughly half the prediction comes from memory of that fold (helix boundaries, which helix pairs pack, haem-pocket identities); the rest from this sequence's own hydrophobic periodicity, which I used to pick the axial register of each helix pair.

**Secondary structure:** A 1–6; B 11–26; C/CD 27–36; E 37–53; EF 54–63; F 64–74 (proximal His F8 = H68); G 78–94; H 100–114.

**Topology:** antiparallel 2-on-2 sandwich — B/E one layer, G/H the other, haem in the cleft; A caps the bottom, F lies on the proximal face against G. Registers (buried face against buried face): B-E i+j≈64, B-G i+j≈101, G-H i+j≈195, E-H i+j≈158. Pocket: B10=F20, CD1=Y33, E7=V41, E11=V45, G8=I85.

**Most confident:** B-E and G-H in-layer pairs (19/44, 23/41, 15/48, 85/109, 92/102) and E-H ends. **Least confident:** everything involving the F segment, the A helix and loops — its placement is the weakest part of the model.

**Main alternative:** B packing over H rather than G (the amphipathicity test fits both), which would swap all B-G pairs for B-H and all E-H for E-G.
