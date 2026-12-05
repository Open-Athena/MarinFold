Both files are written; the list has exactly 255 valid, unique lines (i < j, j − i ≥ 6).

- `protein_3e3875/protein_3e3875_contacts.txt`
- `protein_3e3875/protein_3e3875_script.py`

**Summary**

- **Recognition:** Profilin, plant-like, with an SGSG tag — about 90% sure. Topology, sheet order and the aromatic cluster come from memory of the fold; strand registers and facing come from sequence patterns. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** N-helix 5–14; β1 21–27; β2 32–38; helix 2 43–58; β3 69–71; β4 75–80; β5 84–90; β6 93–100; β7 103–110; C-helix 117–134.
- **Topology:** Antiparallel sheet, order β2-β1-β7-β6-β5-β4-β3. The N- and C-helices pack antiparallel to each other on one face (over β2/β1/β7). Helix 2 and the 60–66 loop cover the other, more hydrophobic face.
- **Most confident:** Hairpin ladders β1–β2 (I25–W34, L22–F37), β6–β7 (V98–L105, I97–A106) and β5–β6 (V86–I97, L85–V98), plus W6–W34.
- **Least confident:** The β3–β4 and β4–β5 registers, where helix 2 sits on the sheet, the F113 loop contacts and the generic hydrophobic filler at the bottom of the list.
- **Main alternative:** A β1–β7 register shifted by one, which flips which sheet face meets the terminal helices. That would replace the β1–β7 pairs (I25–L105, V24–A106, L22–A108) with I25–A106 and V24–L105, and swap the helix-to-sheet partners between the two faces.
