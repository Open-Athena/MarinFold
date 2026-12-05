**Files**
- `protein_91ecfe/protein_91ecfe_contacts.txt` (215 lines, format checked)
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**
- **Recognition:** I did not recognise the specific protein. The strand/helix pattern suggests a PH-like β-sandwich, with low-to-moderate confidence. The topology comes from memory of that fold; registers and facing come from sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 6–12, β2 15–20, long loop 21–47 (treated as disordered, no contacts predicted), β3 48–55, β4 60–66, β5 72–76, β6 80–85, β7 88–94, C-terminal helix 96–111.
- **Topology:** all antiparallel. Sheet 1 is β1-β2-β3-β4 as consecutive hairpins; sheet 2 is β5-β6-β7, packed orthogonally. β1 meets β7 at one closed corner, β4 meets β5 at the other. The helix caps the splayed corner near β1 N-term, β2 C-term and the β5–β6 turn.
- **Most confident:** hairpin ladders — L7–L20, I8–I19, T10–Y17, I83–I91, I81–V93, W75–I81, I73–I83, and β3–β4 pairs (I50–F65, R52–Y63, V51–V64).
- **Least confident:** β2–β3 register (I19–I50, E16–K53), cross-sheet core pairs, and helix packing (F97, F104, F107 against I8, W12, I19, W75).
- **Main alternative:** β6–β7 shifted by one residue would put L90/A92/L94 in the core instead of Y89/I91/V93. A one-residue β2–β3 shift would flip which face of β3/β4 is buried.
