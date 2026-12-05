Both files are written; the contact list has exactly 314 lines, all with i < j and j − i ≥ 6.

- `protein_d37529/protein_d37529_contacts.txt`
- `protein_d37529/protein_d37529_script.py`

**Summary**

- **Recognition:** I read it as a CBM4/9/22-like carbohydrate-binding β-jelly-roll (about 70% sure). Strand order and registers come largely from memory of that fold (the *C. fimi* CenC N1 domain); burial faces come from the sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure (all β):** N 2–8, A′ 12–16, B 19–27, excursion hairpin 34–40/43–47, C 50–59, D 69–76, E 79–88, F 96–103, G 108–116, H 140–150, I 156–164. Residues 117–139 are a long loop.
- **Topology:** two antiparallel five-stranded sheets. The convex sheet is N–B–I–D–G and the cleft sheet is A′–C–H–E–F. F–G is a hairpin closing one edge, and D–E and H–I are tight arcs crossing between sheets.
- **Most confident:** F–G hairpin (V99–F113, V101–L111), H–E (Y81–F149, F85–I145), D–G (Y76–W108, I71–F113) and C–H (F56–F146).
- **Least confident:** everything in 1–49 (N–B, B–I, A′–C), the cross-sheet core pairs, and the loop caps.
- **Main alternative:** 21–27 is the cleft-sheet edge strand and 34–45 is strand B. That would replace all N–B and B–I contacts; the D–I core is unaffected. Register shifts of ±2 are the other main risk.
