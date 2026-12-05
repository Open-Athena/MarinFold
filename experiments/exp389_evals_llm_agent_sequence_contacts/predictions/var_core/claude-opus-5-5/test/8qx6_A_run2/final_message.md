I wrote the ranked list (314 lines, checked) and the script that made it. Treat it as a rough guess: I couldn't pin down the fold, so apart from the hairpins most of the list is speculative.

Files:
- `protein_d37529/protein_d37529_contacts.txt`
- `protein_d37529/protein_d37529_script.py`

**Summary**
- **Recognition:** I'm only moderately sure this is a carbohydrate-binding-module-like β-sandwich (jelly-roll type), from the ~165-residue all-β pattern, the Gly/Asn-rich turns and the C-terminal "FYIDDI" strand. I don't recognise the specific protein. Memory of the fold sets the general sandwich layout; the strand ranges and pairing registers come from the sequence pattern.
- **Strands (no helices):** β1 2–8, β2 11–15, β3 20–27, β4 39–45, β5 50–58, β6 69–77, β7 79–88, β8 97–102, β9 108–115, β10 120–124, β11 139–149, β12 156–162.
- **Topology assumed:** all pairings antiparallel. Hairpins β4–β5 (turn NQGG), β6–β7 (2-residue turn), β8–β9, β11–β12, β2–β3, β9–β10 and β1–β2. Speculative long-range pairings β1–β12, β7–β11, β3–β5 and β3–β9. Two sheets assumed: (β2, β1, β12, β11, β7, β6) and (β3, β10, β9, β8, β4, β5), with hydrophobic residues packing between them.
- **Confidence (scores are heuristic ranks, not probabilities):** highest for cross-strand pairs in the tight hairpins (e.g. 71–84, 41–54, 44–51, 146–159, 99–111). Lowest for the cross-sheet core pairs and the generic hydrophobic filler.
- **Main alternative:** most adjacent strands may form β-arches that cross between sheets rather than same-sheet hairpins (the classic jelly roll). That would move many sequence-neighbour contacts into different long-range partners, especially β1, β3, β5 and β11 pairing with other strands.
