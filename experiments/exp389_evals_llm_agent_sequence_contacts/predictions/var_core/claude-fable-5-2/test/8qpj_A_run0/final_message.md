Files (under `protein_025123/`):
- `protein_025123_contacts.txt` — 570 lines, format checked
- `protein_025123_script.py`

**Recognition.** I believe this is an MTHFR/MetF-like (β/α)8 TIM barrel, with moderate confidence. Fold, strand order and inward/outward parity come mostly from memory of that family; the registers come from the sequence pattern. Scores are heuristic ranks, not probabilities.

**Secondary structure.**
- Strands: β1 5–11, β2 44–50, β3 84–92, β4 113–120, β5 149–155, β6 173–180, β7 201–208, β8 270–277.
- Helices: α1 22–40, α2 66–79, α3 97–110, α4 135–146, α5 159–169, α6 182–195, inserted α7a 211–223 and α7b 228–242, α7 246–266, α8 282–296.

**Topology.** Closed parallel barrel, strand order 1-2-3-4-5-6-7-8-1, shear 8. Each helix k sits outside, antiparallel, crossing from strand k (top) to strand k+1 (bottom).

**Most confident.** Paired inward residues on adjacent strands (Q9–H47, Q9–E275, M49–C88/Q90, Q90–V118, Y173–L202) and outward strand residues against the hydrophobic helix faces (I6–L292, F207–M252, L178–I184).

**Least confident.** The β5 facing (both parities are hedged), helix–helix pairs, the α7a/α7b hairpin and the long loops (52–65, 121–134).

**Main alternative.** A register shift of ±2 on individual strands, or flipped β3/β5 facing. That would replace the lateral strand pairs for those strands and change which of their residues touch the helices; the overall topology would stay the same.
