Both files are written and validated (215 unique pairs, all j−i ≥ 6, ranked).

**Files**
- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**

I did not recognise this as a specific protein. The `GP` N-terminus is a 3C-protease tag remnant, so it is likely a structural-genomics construct. The overall architecture (N-terminal amphipathic helix, long loop, a run of short antiparallel strands, C-terminal amphipathic helix) is NTF2/SnoaL-like in flavour, but I am ~25% confident at best, so essentially none of the prediction is copied from a remembered fold — it comes from periodicity and turn analysis of this sequence.

Elements: α1 3–13; β1 16–21; long loop 22–48 (F36, M40, Y25 packing); β2 49–55; β3 61–66; β4 73–76; β5 80–86; β6 89–95; α2 96–110.

Topology assumed: all-antiparallel, strongly curved sheet, spatial order β1-β2-β3-β4-β5-β6 (β2/β3, β3/β4, β4/β5, β5/β6 are hairpins; β1 joins the β2 edge). Buried faces: Y17/I19, I50/R52/L54, F62/V64/T66, I73/W75, I81/I83/F85, Y89/I91/V93. α1 packs on the concave face (W12 central); α2 covers L90/A92/L94.

Most confident: the β4/β5/β6 ladders (83-91, 75-81, 73-83, 81-93) and β2/β3 (54-62, 52-64). Least confident: helix placements, the β1–β2 register, and all cone-closure pairs.

Main alternative: β1 pairing with β6 instead of β2 (or an off-by-one β5/β6 register, hedged at ranks ~70). That would relocate ~20 long-range pairs and swap which face of β6 is buried.
