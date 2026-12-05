Both files are written and the contact list passes the format checks (471 unique lines, i < j, j − i ≥ 6, sorted by score, no glycine pairs).

- `protein_116a9d/protein_116a9d_contacts.txt`
- `protein_116a9d/protein_116a9d_script.py`

**Summary**

- **Recognition:** I believe this is a chalcone-isomerase-fold protein, probably yeast Aim18/Aim46 (fatty-acid-binding-like; GxGxR motif, R45/Y55 ligand pair). Fairly sure of the family, unsure of the exact protein. Most of the topology comes from memory of that fold, the registers from sequence pattern; nothing was looked up.
- **Secondary structure:** N-terminal strands 11–16, 18–23, 31–34. Sheet strands a 35–48, b 50–63, c 120–127, d 172–180, e 183–189, f 192–199. Helices α1 65–79, α2 96–104, α3 107–118, α4 129–148, α5 155–171, α6 204–229, α7 233–247.
- **Topology:** antiparallel sheet in order d-e-f-a-b-c; α6 and α4 pack over the a/b hairpin, α7 over d/e, α5 in an outer layer, N-terminal strands under the opposite face.
- **Most confident:** a–b hairpin (R45–Y55, I40–Y60, L39–V61), then e–f and d–e hairpins (F184–Y198, K175–E187).
- **Least confident:** helix–sheet and helix–helix pairs, α1–α3, N-terminal strands.
- **Alternative:** order c-a-b-f-e-d, which swaps f–a for f–b and c–b for c–a; the hairpin contacts are unchanged.

Scores are heuristic ranks, not probabilities.
