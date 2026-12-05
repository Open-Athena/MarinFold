Files (both pass the format check: 494 unique lines, i < j, j − i ≥ 6, sorted by score):
- `protein_4c435d/protein_4c435d_contacts.txt`
- `protein_4c435d/protein_4c435d_script.py`

**Summary**

- **Recognition:** HAD-superfamily hydrolase, β-phosphoglucomutase-like (motifs DxDGxxxDT, SSS, GKPAP, FED); fairly sure. About 70% of the prediction is fold memory; registers and helix faces come from the sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:**
  - Core strands: S1 21–28, S2 147–153, S3 175–180, S4 207–213, S5 226–232, S6 250–254.
  - Cap helices: A 35–57, B 68–76, C 79–92, D 105–125.
  - Core helices: α5 134–146, α6 157–173, α7 191–203, α8 214–224, α9 237–247, α10 255–260.
- **Topology:** Parallel sheet, order S3-S2-S1-S4-S5-S6. α5, α6 and α10 sit on one face; α7, α8 and α9 on the other. The cap is an up-down four-helix bundle inserted after S1.
- **Most confident:** S1–S2, S1–S4 and S4–S5 in-register pairs (L25–F211, L25–V151, F26–V152), and active-site pairs (D27–D213, D27–K188, S153–K188).
- **Least confident:** cap helix A–D packing, cap insert loops 58–67 and 92–104, α9 and α10 contacts, and S2–S3 and S5–S6 registers.
- **Main alternative:** a one-residue register shift between strands, which flips side-chain parity and would swap the in-register pairs for the low-ranked hedges; the top of the list would suffer most. The cap bundle could also pair A with C rather than A with D.
