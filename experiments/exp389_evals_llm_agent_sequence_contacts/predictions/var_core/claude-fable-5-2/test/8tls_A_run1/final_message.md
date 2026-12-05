The contact list and its generating script are written and pass the format checks (220 lines, i < j, j − i ≥ 6, no duplicates, no glycines).

**Files**
- `protein_fba9bc/protein_fba9bc_contacts.txt`
- `protein_fba9bc/protein_fba9bc_script.py`

**Summary**

- **Recognition:** Group-I truncated (2/2) haemoglobin, fairly sure (~85%), from the two Gly-Gly motifs (7–8, 54–55), the proximal His68 and a gapless match to my memory of the *Paramecium* and *M. tuberculosis* HbN sequences. Roughly 70% of the ranking comes from memory of that fold; the rest is helical periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** all helical — A 2–6, B 9–25, C 27–33, E 38–53, extended pre-F 56–63, F 64–69, G 75–91, H 96–114.
- **Topology:** B/E antiparallel pair stacked on G/H antiparallel pair. B runs antiparallel to G, E crosses G/H, the short A turn sits on the E C-terminus and H N-terminus, and pre-F/F lies along the H C-terminus.
- **Most confident:** the distal-pocket and B/E/G core pairs: F20–V81, F20–V45, V45–V81, I19–I85, L49–I85, I15–L89, F20–V41, Y33–V41, L89–L103.
- **Least confident:** A-region contacts (L2, Y3), pre-F Tyr59 against helix H, the H-helix face assignment, and surface salt bridges.
- **Main alternative:** helix H rotated or shifted by one turn relative to G, with E not touching H. That would shift the G/H pairs by ±3–4 residues and remove the E/H and pre-F/H pairs.
