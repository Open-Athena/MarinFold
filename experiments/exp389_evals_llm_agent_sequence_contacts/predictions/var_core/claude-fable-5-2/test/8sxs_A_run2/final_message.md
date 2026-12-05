Both files are written and checked: 239 lines, no duplicate pairs, all with i < j and j − i ≥ 6, no glycine pairs.

- `protein_417273/protein_417273_contacts.txt`
- `protein_417273/protein_417273_script.py`

**Summary**

- **Recognition:** Nudix-hydrolase family (MutT/MTH1-like), from a degenerate Nudix box (G32 … R47-E48-A49-x-E51-E52-x-G54-F55). Family: fairly sure; this specific protein: not recognised. Roughly 70% of the prediction comes from memory of the Nudix fold, the rest from sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Elements:** βA 3–10, βB 16–19, βC 26–29, helix I 40–53, βD 60–66, βE 69–78, βF 94–99, helix II 111–123.
- **Topology:** α/β/α sandwich with sheet order B-A-E-D. A/B and D/E are antiparallel hairpins (D/E turn at G67-D68); A is parallel to E. Helix I packs on one face; βC, βF, the 104–108 aromatics and helix II cover the other (pocket) face.
- **Most confident:** D/E hairpin pairs (63–72, 62–73, 62–71, 63–70, 60–75), then A/E (5–71, 7–73, 3–69) and A/B (7–18, 8–17).
- **Least confident:** helix-to-sheet contacts, the C/F pairing and the catalytic-cluster pairs, plus 23 generic hydrophobic filler pairs at the bottom.
- **Main alternative:** A pairing with D instead of E, or the helices on swapped faces. Either would keep the hairpin contacts but replace most A/E and helix–sheet pairs.
