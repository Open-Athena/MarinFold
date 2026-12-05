**Files**
- `protein_21209f/protein_21209f_contacts.txt` (291 pairs)
- `protein_21209f/protein_21209f_script.py`

**Summary**

I recognised this as the **YqeY / GatB_Yqey family (Pfam PF09424)** — motifs AMKAKDK, KQRRDS, GRQDLAD, LTEEE, AESGAA, MQDMGKVMGVL, QGRAD, GKVSGLV match my memory of *B. subtilis* YqeY closely. Confidence in the family: fairly high; confidence in atomic detail from memory: low. From memory I took only "all-α up-down bundle"; every register came from the sequence (Pro/Gly placement, helical hydrophobic moments, register scanning).

Helices: H1 7–29, H2 31–50, H3 55–74, H4 78–96, H5 100–115, H6 120–132, H7 139–152. Linkers: G30, NDDD 51–54, AAG 75–77, MPQP 97–99, SGAAG 116–119, KPQIQG 133–138 — all short, forcing consecutive helices to be antiparallel neighbours (up-down-up-down…). Composition (no His/Cys/Trp, one Phe/Tyr, 8 Met) supports an all-α, charge-rich fold.

Most confident: the consecutive-hairpin registers — H3/H4 i+j≈153 (Y73–L81, M62–L92, L59–F95, R66–E88), H4/H5 ≈196, H5/H6 ≈234, H6/H7 ≈273 (M124–V148, L131–M141), H2/H3 ≈108. Least confident: everything involving H1 and the non-consecutive helix pairs, which depend on the global packing.

Main alternative: residues 7–50 being a single kinked helix (G30 a packing Gly, not a cap). Then H1 lies opposite H4 instead of H2, giving a long two-helix hairpin; I hedged by including H1/H4 at i+j≈106 at high hedge weight.
