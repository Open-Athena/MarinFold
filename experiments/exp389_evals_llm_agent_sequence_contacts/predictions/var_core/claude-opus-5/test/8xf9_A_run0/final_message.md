Files written:

- `protein_a1a09b/protein_a1a09b_contacts.txt` (538 ranked pairs)
- `protein_a1a09b/protein_a1a09b_script.py`

**Recognition.** I recognised this as a class-III periplasmic binding protein (Pfam PF01497, FhuD/FeuA/TroA/IsdE iron-siderophore-binding lipoprotein family) — ~70% confident. The cue is the β1 motif `QPKRVVSLA` (26–34), matching FeuA's `GKPKRVVVLE`, plus the length and a long mid-chain "backbone" helix. The *fold class* comes from memory; every SSE boundary, register and face assignment was derived from this sequence's hydrophobic periodicity.

**SSEs.** β0 16–21; β1 29–34; α1 39–47; β2 48–53; α2a 60–74, α2b 76–82; β3 85–89; α3 93–103; β4 104–109; α4 113–128; backbone helix α5 133–155; β5 158–163; β6 169–173; α6 181–191; α7 193–203; β7 204–209; β8 220–224; α8 231–243; β9 250–255; β10 258–262; α9 265–281. Residues 1–12 treated as a disordered lipoprotein linker.

**Topology.** Two pseudo-symmetric 3-layer α/β lobes joined by α5. N-lobe sheet β0‑β2‑β1‑β3‑β4 (β0 antiparallel edge, rest parallel, Rossmann-like 2‑1‑3‑4), α1/α4 above, α2/α3 below. C-lobe sheet β6‑β5‑β7‑β8‑β9‑β10 (β5/β6 and β9/β10 antiparallel hairpins, rest parallel), α6/α7/α8 below, α5 and α9 above. Ligand cleft between lobes (Y37, Y54, R111/R113, Y166, Y216).

**Most confident:** cross-strand ladders β5‑β7, β7‑β8, β8‑β9, β1‑β3, β3‑β4 and the β9‑β10 hairpin. **Least confident:** β0 placement, inter-lobe pairs, α9 position, and all loop contacts.

**Main alternative:** a strictly symmetric C-lobe with β5–β6 parallel (not a hairpin) and a 4-stranded C-lobe sheet with β9/β10 packing off-sheet. That would delete the β5‑β6 and β8‑β9/β9‑β10 ladders and shift ~60 pairs in the C-lobe.
