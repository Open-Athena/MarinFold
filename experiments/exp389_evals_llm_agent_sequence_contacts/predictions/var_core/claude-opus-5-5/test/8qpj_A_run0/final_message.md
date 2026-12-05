I wrote both files: 570 lines, all with i < j and j − i ≥ 6.

- `protein_025123/protein_025123_contacts.txt`
- `protein_025123/protein_025123_script.py`

**Summary**

- **Recognition:** I didn't confidently recognise this protein. It looks like a two-domain α/β protein built on parallel sheets. I wondered about the Asp/Glu racemase superfamily (maleate isomerase-like), but I'm not sure. None of the contacts come from memory of a specific structure; only the general "parallel sheet with helices packed on it" layout does.
- **Predicted secondary structure:**
  - Strands: β1 4–11, β2 44–50, β3 70–77, β4 86–92, β5 114–120, β6 149–154, β7 162–167, β8 200–208, β9 268–274.
  - Helices: α1 22–39, α2 97–110, α3 135–145, α4 175–194, α5 210–222, α6 228–242, α7 246–261, α8 282–296.
- **Assumed topology:** two parallel sheets. Domain 1 runs β2-β1-β3-β4-β5 (flavodoxin-like) and domain 2 runs β7-β6-β8-β9. I lined up neighbouring strands by matching hydrophobic residues. Each helix sits on the strands next to it, and consecutive helices (α5–α8, α3–α5) pack antiparallel with some salt bridges.
- **Confidence:** the scores are heuristic ranks, not probabilities. I trust the strand-pair contacts most (e.g. 6–45, 10–76, 73–87, 151–201, 203–270). I trust the helix–sheet and helix–helix pairs, and the hydrophobic background pairs used to fill the list, least.
- **Main alternative:** a Rossmann order (3-2-1-4-5), or a single larger sheet joining the two domains. Either would swap which strands pair, so the β1–β3 and β6–β8 contacts would become β1–β4 or contacts between the two domains.
