I wrote both files. The contacts file has exactly 220 ranked lines in "i j score" format, with i < j and j − i ≥ 6.

- `protein_fba9bc/protein_fba9bc_contacts.txt`
- `protein_fba9bc/protein_fba9bc_script.py`

**Summary**

- **Recognition:** I think this is a group I truncated (2/2) hemoglobin, like trHbN. I'm fairly sure, about 80%. The clues are the Gly-Gly motifs at the AB corner (G7–G8) and the EF corner (G52–G55), and the stretch "GGPQDYTGKSMPEAH", which closely matches trHbN's "GGPEPYTGAPMKQVHQ". From that I placed key heme-pocket residues: B10 = F20, CD1 = Y33, E7 = V41, E11 = V45 and proximal His F8 = H68. About 60% of the top-ranked pairs come from memory of the globin fold. The rest come from a hydrophobic-periodicity scoring of the helices.
- **Secondary structure (all helical):** A 1–6 (very short), B 9–25, C/CD 27–34, E 36–51, pre-F/F 58–70, G 72–90, H 96–114.
- **Topology:** a two-on-two helical sandwich. B packs against E and G runs antiparallel to H. B crosses G, E C-terminus packs against the pre-F region, and F sits against H. The heme lies between E (distal side) and F (proximal side).
- **Confidence (scores are heuristic ranks, not probabilities):** Most confident are the G/H pairs (89–102, 86–105, 82–109, 85–106) and the distal pocket (20–45, 20–41, 20–33, 33–41, 16–42). Least confident are the A-helix contacts, the F/H and E/H pairs, and the lower-ranked filler.
- **Main alternative:** a different B/E or B/G crossing register, for example B and G running parallel. That would move most B–G and B–E pairs by 3–4 residues, but the G/H pairs would stay.
