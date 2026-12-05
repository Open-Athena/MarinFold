I wrote the ranked list of 220 contacts and the script that produced it. The list is built from memory of the fold plus my own guesses about which helix faces pack together. Nothing was checked against a structure.

Files:
- `protein_fba9bc/protein_fba9bc_contacts.txt` (220 lines)
- `protein_fba9bc/protein_fba9bc_script.py`

**Recognition:** I'm fairly sure (about 85%) this is a group I truncated hemoglobin with the 2-on-2 globin fold. The Gly-Gly motifs at 7–8 and 54–55, the start "SLYxxLGG" and the proximal His68 all fit. It is very close to the *Paramecium*/*Synechocystis* trHbN family. About 70% of the ranking comes from memory of that fold; the rest is hydrophobic-periodicity scoring. The scores are heuristic ranks, not probabilities.

**Secondary structure:** A helix 2–6 (very short), B 9–24, C 27–33, E 37–51, pre-F/F 62–70, G 72–91, H 96–114.

**Topology:** B and E cross over one face of the heme, with the B-E crossing near A16/I42. G and H form an antiparallel pair, assumed to pair residues whose numbers add up to about 191. B also packs against G, and the A helix touches the C-terminal end of H.

**Confidence:** The most confident contacts are the G-H core pairs (82-109, 89-102, 86-105, 79-113) and the distal heme-pocket pairs (F20 with Y33, I42, V45 and L79). The least confident are the E-G, C-G and F-H pairs and the polar fill near the end of the list.

**Main alternative:** If the G/H or B/E pairing is shifted by one helical turn (about 3–4 residues), most long-range pairs move by i±3/4. That would mainly cost precision in the top L/5.
