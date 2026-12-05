Both files are written.

**Files**
- `protein_fef4d8/protein_fef4d8_contacts.txt` (384 lines, `i j score`)
- `protein_fef4d8/protein_fef4d8_script.py`

**Summary**

I recognised the family, not the exact protein: a PAPS/APS-reductase homologue (Pfam PF01507, adenine-nucleotide α-hydrolase / N-type ATP-PPase fold, CysH-like). Confidence high (~80%) — the `GFNGGKDC` phosphate loop, `xLHL` of α1, the `PD(V/I)P` turn, the `RR` loop, `NPL..W`, and the C-terminal `YDRGY.S.G` all align to CysH, with a ~25-residue internal deletion and no catalytic C-terminal Cys tail. Maybe half the prediction comes from fold memory; helix faces and strand burial were computed from this sequence's own periodicity.

**Elements:** H1 8–20, H2 28–42 (N-terminal hairpin); β1 45–50, P-loop 51–58, α1 59–72, β2 79–85, α2 93–106, β3 108–113, α3 116–127, β4 130–136, RR loop 137–141, insert 142–158, β5 159–164, α4 170–183, β6 185–190, tail 191–202.

**Topology:** central all-parallel sheet, order 3-2-1-4-5-6; α1/α3/α4 on one face, α2 and the 142–158 insert on the other; N-terminal helix hairpin over β1/β4 on face B; strand C-termini form the active-site edge.

**Most confident:** β1–β2 and β4–β5–β6 ladders, α1–sheet packing, H1/H2 hairpin register. **Least confident:** everything involving 137–158 and the C-terminal tail, and β3's exact register.

**Main alternative:** sheet order 2-3-1-4-5 (β2/β3 swapped), which would move all β3 contacts from β2 to β1, and the N-terminal hairpin sitting on face A instead.
