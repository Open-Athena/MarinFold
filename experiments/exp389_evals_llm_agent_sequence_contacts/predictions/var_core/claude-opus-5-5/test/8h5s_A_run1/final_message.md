I wrote both files: 494 ranked pairs, all with j − i ≥ 6.

- `protein_4c435d/protein_4c435d_contacts.txt`
- `protein_4c435d/protein_4c435d_script.py`

**Recognition:** I'm fairly sure (about 85%) this is a HAD-superfamily phosphatase with a C1 helical cap, similar to β-phosphoglucomutase or phosphoglycolate phosphatase. The clues are motif I (DLDGVLTD, D27/D29), motif II (SSS, around 153–155), motif III K188 and motif IV (FED, 211–213). About 70% of the ranking comes from remembering this fold. The rest comes from hydrophobic periodicity in the sequence. Scores are heuristic ranks, not probabilities.

**Secondary structure (assumed):**
- Strands: β1 21–27, β2 148–153, β3 170–175, β4 206–212, β5 225–231, β6 249–254.
- Cap helices: 35–56, ~62–75, 84–95, 105–111 and 114–127.
- Core helices: 134–146, 157–165, 191–202, 214–223, 236–247, 255–260.

**Topology:** one parallel sheet in the order 6-5-4-1-2-3. Helices 134–146 and 157–165 sit on one face; helices 191–202, 214–223 and 236–247 sit on the other. The cap helices form a bundle inserted after β1.

**Most confident:** pairings between neighbouring strands in the core (β1–β4, β1–β2, β4–β5, β5–β6), and the active-site cluster (D27, D29, S154, K188, E212, D213).

**Least confident:** contacts within the cap and between the cap and the core, the exact register of β3, and the generic hydrophobic filler at the bottom of the list.

**Main alternative:** a different cap-helix arrangement or a shifted strand register (±1–2). That would move most of the cap and helix–strand pairs, but the core strand order would stay the same.
