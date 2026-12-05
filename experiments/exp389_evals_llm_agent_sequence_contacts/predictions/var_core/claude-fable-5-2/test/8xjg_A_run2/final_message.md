The contact list and its generating script are written; the list has exactly 291 lines in the required format.

- `protein_21209f/protein_21209f_contacts.txt`
- `protein_21209f/protein_21209f_script.py`

**Summary**

- **Recognition:** I believe this is a GatB/YqeY-domain protein (YqeY-like), moderately sure. From memory I used only the fold class: all-alpha, a 4-helix bundle followed by a 3-helix bundle. Registers and pairings come from the sequence pattern and loop lengths.
- **Helices:** H1 7–24, H2 26–44, H3 52–76, H4 78–96, H5 100–116, H6 120–136, H7 139–152. Residues 1–6 are treated as a disordered tag.
- **Topology:** H1–H4 form an up-down-up-down bundle with core layers (I10, I39, L59, F95), (L13, L36, M62/V63, L92), (Q17, I32, R66, E88), (M21, L29, V70, V84), (K24, Y73, L81). H5–H7 form an up-down-up bundle with layers (V105, L131, M141), (I109, M128, V144), (A112/I113, M124, V148). Scores are heuristic ranks from an idealised helix model averaged over both handednesses, not probabilities.
- **Most confident:** the H3–H4 hairpin (Y73–L81, L59–F95) and the C-terminal core (V105–L131, I109–M128, L131–M141).
- **Least confident:** H1's register against H2 and H4, loop residues I48/L50, and the inter-domain pairs, which are guesses.
- **Main alternative:** H2 starting at residue 31, which shifts H1 by one turn (H1–H2 pairs such as M21–I32, L13–I39) and changes the H1–H4 pairs.
