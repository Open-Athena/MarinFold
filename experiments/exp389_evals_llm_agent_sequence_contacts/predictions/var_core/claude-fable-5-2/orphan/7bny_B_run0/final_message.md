Files (both in `protein_36765b/`):
- `protein_36765b_contacts.txt` — 266 lines, format checked
- `protein_36765b_script.py`

**Summary**

- **Recognition:** I did not recognise the protein or its family. Nothing comes from memory of a specific fold; the prediction is sequence pattern only (turn motifs and hydrophobic alternation). Scores are heuristic ranks, not probabilities.
- **Secondary structure:** essentially all-β. Strands: B 12–19, C 24–31, D 33–45, E 49–55, F 58–62 (weak), G 71–81, H 84–95, I 98–103 (weak), K 114–125, M 128–137. Possible short helix at 102–112.
- **Topology assumed:** antiparallel up-and-down meander (barrel or orthogonal-sandwich-like) with hairpins B-C, C-D, D-E, E-F, G-H, H-I and K-M. Registers were chosen to put L13/I15/L17/F19, L24/A26/I28, L34…L44 and I51/F53 on one buried face. Closure is guessed as M against B.
- **Most confident:** in-register pairs of the B-C, C-D, D-E and G-H hairpins (e.g. 79-86, 15-28, 29-35, 42-51, 75-90, 27-37 salt bridge).
- **Least confident:** all long-range pairs (B-M closure, H-K, F-G), and the H-I and K-M registers.
- **Main alternative:** a 3-residue turn at 20–23 or a 2-residue turn at 31–32 shifts those registers by one. A turn at 122–123 instead of 126–127 would replace the K-M ladder with K-L pairs, with 128–138 possibly a C-terminal helix.
