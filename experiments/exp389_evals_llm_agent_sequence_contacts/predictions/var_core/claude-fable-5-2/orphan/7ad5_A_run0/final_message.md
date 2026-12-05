Both files are written and the list is validated: 230 unique lines, i < j, j − i ≥ 6, sorted by score.

- `protein_578de4/protein_578de4_contacts.txt`
- `protein_578de4/protein_578de4_script.py`

**Summary**

- **Recognition:** I did not recognise the protein. The only remembered motif is the cysteine-stabilised α/β pattern (helix CxxxC bonded to strand CxC); about 5% of the list comes from memory, the rest from sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** strands A 4–9 and B 12–16 (hairpin), helix 20–37, strands C 41–51, D 55–62, E 69–84 (long, probably kinked near 75/76), F 88–97, G 108–113, H 117–120.
- **Topology:** antiparallel meander C–D–E–F, with G and H tentatively added beyond F. The helix lies on the hydrophobic face of C/D/E, tied by C22–C69 and C26–C71. C3–C119 links the termini, and the N-terminal hairpin covers the E/F hydrophobic face.
- **Most confident:** the three disulfides; C–D hairpin pairs (i+j=107, e.g. 49–58, 47–60, 48–59); E–F pairs (i+j=173, e.g. 80–93, 78–95); D–E pairs (i+j=131, e.g. 60–71, 58–73).
- **Least confident:** helix-to-sheet pairs other than the disulfides, the F–G register, and where the N-terminal hairpin sits.
- **Main alternative:** the E–F register shifted by one (a three-residue DEN turn, i+j=172), which puts sheet-covering layers on both faces and replaces all the E–F pairs; the largest of these are included mid-list as a hedge. A second alternative is the helix running antiparallel to E, which swaps the disulfide partners (22–71, 26–69).
