I've written both files. The ranking comes mostly from what I remember of the globin fold, adjusted by a hydrophobic-face analysis of this sequence. Scores are heuristic ranks, not probabilities.

- `protein_fba9bc/protein_fba9bc_contacts.txt` (220 lines; checked that every pair has i < j and j − i ≥ 6)
- `protein_fba9bc/protein_fba9bc_script.py`

**Summary**

- **Recognition:** I'm fairly sure (about 80%) this is a group I truncated ("2-on-2") hemoglobin, related to Mycobacterium HbN and Tetrahymena trHb. The clues are the Gly-Gly motifs at 7–8 and 54–55, a phenylalanine at the B10 position (F20), tyrosine Y33 near the CD1 position, and proximal histidine H68. About 70% of the ranking comes from memory of that fold; the sequence pattern only fixed the helix faces and registers.
- **Secondary structure:** A helix 1–6 (one turn), B 9–25, C 27–33, E 36–51, pre-F/F 56–71, G 72–91, H 96–115.
- **Topology:** B/E helices sit over the G/H pair, with the heme between E and F. G/H is an antiparallel hairpin (82↔106 anchor). B crosses E on the distal heme side, and B also touches G. Smaller proximal F/G/H cluster at 64/78/109; E's C-terminal end touches H.
- **Most confident:** G/H core pairs (85–102/103, 86–102, 78/79–109, 82–105) and distal-pocket pairs F20–V45, F20–V41, F20–Y33.
- **Least confident:** contacts of the A helix with H and E, the pairs involving Y59, and the salt bridges.
- **Main alternative:** B lying antiparallel along E rather than crossing it. That would shift B–E pairs to i + j ≈ 61–63 and shrink the B–G contacts.
