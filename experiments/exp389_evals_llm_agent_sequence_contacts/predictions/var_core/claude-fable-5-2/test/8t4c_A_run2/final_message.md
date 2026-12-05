**Files**
- `protein_fccd57/protein_fccd57_contacts.txt` (279 lines)
- `protein_fccd57/protein_fccd57_script.py`

**Summary**

**Recognition:** I recognised this as a TlpA/ResA-like thiol-disulfide oxidoreductase (thioredoxin fold), fairly confidently, from the CPSC motif, the cis-Pro "ATPTT" and the helix+strand insert. Roughly 80% of the prediction comes from memory of that fold, via mental alignment to E. coli thioredoxin and ResA; the rest is sequence periodicity. Scores are heuristic ranks, not probabilities.

**Secondary structure:** residues 1–18 disordered; N-terminal hairpin βN1 19–23 and βN2 28–32; β1 39–45; α1 50–66 (CPSC helix, kinked at P57); β2 69–76; α2 80–91; β3 96–101; α3 103–110; β4 117–122; β5 125–131; α4 135–147.

**Topology:** sheet order (βN1–βN2)–β3–β2–β1–β4–β5. β1, β2 and β3 are parallel; β4 is antiparallel to β1, and β5 to β4. α1 and α4 pack on one face, α2 and α3 on the other.

**Most confident:** the β1/β4 ladder (44–119, 42–121, 43–120), the β1/β2 ladder (42–73, 41–72, 44–75) and the β4/β5 hairpin.

**Least confident:** the N-terminal hairpin's placement, the β2/β3 register, and the individual helix–sheet pairs.

**Main alternative:** a one-residue register shift of β4/β5 against β1 would flip which face I119, I121, I126 and I130 occupy, swapping the partners of α4 and α3. Separately, the N-terminal hairpin may pack elsewhere.
