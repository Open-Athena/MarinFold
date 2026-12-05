Both files are written, and the list passes the format checks (220 unique lines, i < j, j − i ≥ 6).

- `protein_fba9bc/protein_fba9bc_contacts.txt`
- `protein_fba9bc/protein_fba9bc_script.py`

**Summary**

- **Recognition:** group-I truncated haemoglobin (trHbN, "2-on-2" globin), fairly confident; exact species unknown. Roughly 70% of the ranking comes from memory of globin packing, the rest from this sequence's amphipathic pattern. Nothing was looked up. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** A 2–6, B 9–22, C (3₁₀) 23–29, E 36–51, extended pre-F 56–64, F 65–70 (proximal His68), G 74–91, H 97–114. No strands.
- **Topology:** B/E helix pair stacked on the antiparallel G/H pair. B crosses E at Ala16–Ile42 and packs antiparallel on G. The haem sits between E (distal) and F (proximal).
- **Most confident:**
  - Distal cluster: Phe20–Val45, Ile19–Val81, Ile19–Ile85, Val45–Val81, Phe20–Val41.
  - G/H core: 89–102, 85–106, 82–109, 78–113.
  - B/G: 15–89, 12–89.
- **Least confident:** N-terminal A-helix placement (Leu2, Tyr3, Leu6), pre-F contacts (Tyr59, Met64), C-region contacts, salt bridges, and the 26 generic filler pairs at the bottom.
- **Main alternative:** a G/H register shifted by one turn (3–4 residues) would re-pair most of the G–H contacts. Placing the A helix on H rather than on the E C-terminus would change only the pairs involving residues 2–6.
