I wrote both files. The contact file has exactly 215 lines, and every pair is at least 6 residues apart. The scores are heuristic ranks, not probabilities.

- `protein_91ecfe/protein_91ecfe_contacts.txt`
- `protein_91ecfe/protein_91ecfe_script.py`

**Summary**

- **Recognition:** I didn't recognise this protein or its family. Nothing comes from memory of a specific fold. The prediction rests on the alternating hydrophobic pattern, which suggests a mostly-beta protein, plus general rules for how hairpins pair.
- **Secondary structure:** strands β1 5–10, β2 16–21, β3 48–55, β4 60–66, β5 72–76, β6 79–85 and β7 88–95. Residues 102–108 may be one more strand. Residues 22–47 look like a long loop that isn't regular structure.
- **Topology:** two antiparallel hairpins, β1–β2 and then a meander β3–β4–β5–β6–β7, with the turns at 56–59, 67–71, 77–78 and 86–87. I gave low weight to three guesses: β2 next to β3, β1 pairing with the C-terminal strand, and β3 with β7 closing a small barrel.
- **Most confident:** the pairs directly across each hairpin: 50–65, 51–64, 52–63, 83–90, 80–93, 74–81, 64–74 and 7–20.
- **Least confident:** the long-range pairs between sheets and the generic pairs among core hydrophobic residues, which fill most of the list past about rank 60.
- **Main alternative:** the strands could close into an SH3- or OB-like barrel with a different closing pair, or β1–β2 could join the meander sheet at an edge. Either would mostly change the long-range contacts, not the hairpin pairs at the top of the list.
