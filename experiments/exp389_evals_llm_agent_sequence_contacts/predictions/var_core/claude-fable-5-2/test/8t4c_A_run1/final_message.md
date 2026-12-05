Files (both in `protein_fccd57/`):
- `protein_fccd57_contacts.txt` — 279 lines, format checked
- `protein_fccd57_script.py`

**Summary**

- **Recognition:** TlpA/ResA-like thioredoxin-fold thiol-disulfide oxidoreductase (CPSC motif, cis-Pro116); fairly sure. About 70% of the prediction is fold memory — strand registers come from an ungapped alignment to E. coli thioredoxin as I remember it — the rest is sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** N-terminal hairpin 19–23/28–32; β1 38–45; α1 50–66; β2 70–76; α2 80–91; insert strand 95–100; α3′ 102–111; β3 116–121; β4 125–131; α4 135–147.
- **Topology:** sheet order ins–β2–β1–β3–β4. β1/β2 and β2/ins are parallel; β1/β3 and β3/β4 are antiparallel. α1, α2 and α4 sit on one face, α3′ and the N-terminal hairpin on the other.
- **Most confident:** core sheet ladders (L42–Y73, F44–I75, V41–V72, L42–I119, V41–I120, I119–D128, T117–I130), C49–P116, and α1/α4 packing on the sheet.
- **Least confident:** N-terminal hairpin placement, the insert-strand register (24 vs 26 offset, averaged), and α2 contacts.
- **Main alternative:** β3/β4 register shifted by one (three-residue turn), which would flip β4's faces and change all β3–β4 and β4–α4 pairs. A second alternative is the hairpin extending the sheet edge instead of covering its face.
