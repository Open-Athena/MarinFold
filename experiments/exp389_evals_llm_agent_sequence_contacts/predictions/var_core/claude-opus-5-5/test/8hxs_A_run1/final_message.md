I wrote the 190-pair list and the script that generated it. The format checks pass: 190 lines, all unique, every pair has i < j and j − i ≥ 6.

- `protein_b7fb7f/protein_b7fb7f_contacts.txt`
- `protein_b7fb7f/protein_b7fb7f_script.py`

**Recognition:** This looks like an immunoglobulin V-set domain, an antigen-receptor-like V domain. I'm fairly sure of the family (about 80%) but don't know the specific protein. The evidence is Cys15/Cys80 with Trp25 (the Cys…W…YYC pattern), a D74 in "KEDSGKYYC", and an FGxG-like "TFGKP" motif. Its first framework region is short, so the usual A strand seems to be missing. About 70% of the prediction comes from memory of the V-domain fold, mapped onto this sequence by analogy with antibody light-chain V domains. The rest comes from which residues alternate between buried and exposed in each strand. The scores are heuristic ranks, not probabilities.

**Strands:** A′ 1–6, B 10–18, C 22–28, C′ 34–41, C″ 43–47 (weak), D 50–57, E 60–68, F 75–84, G 89–100. F70 caps the bottom of the core.

**Topology:** Two sheets packed face to face. One sheet is B-E-D, with B–E and D–E antiparallel. The other is A′-G-F-C-C′, all antiparallel except A′–G, which is parallel. B sits over F (disulfide) and E over C.

**Most confident:** the C15–C80 disulfide, then Trp25 packing against C15, C80, V63 and L37, then I13–Y78 and K53–D74.

**Least confident:** pairs on the exposed face of the C-C′-F-G sheet, contacts in the third hypervariable loop (residues 81–90), and the A′–G register.

**Main alternative:** a strand A that pairs with B instead of with G. That would swap the A′–G contacts for A–B ones and shift which core residues touch residues 1–6.
