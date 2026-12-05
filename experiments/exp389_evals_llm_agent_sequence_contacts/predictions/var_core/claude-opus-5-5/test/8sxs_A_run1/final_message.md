I wrote the 239 ranked pairs. The script runs and the output has exactly 239 lines in the `i j score` format, with i < j and j − i ≥ 6 guaranteed by the code. Nothing has been checked against a real structure.

Files:
- `protein_417273/protein_417273_contacts.txt`
- `protein_417273/protein_417273_script.py`

**Summary**
- **Recognition:** I'm fairly sure this is a **Nudix hydrolase**. Residues 31–55 match the Nudix box (G…REAREEGGF), with the classic "GxWxLPxGG" just before it. My memory of this fold is too vague for exact strand order or registers. About half the prediction (element boundaries, two helices sandwiching a sheet) comes from the fold; the pairings and registers come from sequence patterns. The scores are heuristic ranks, not probabilities.
- **Secondary structure (assumed):** β1 4–10, β2 14–20, β3 25–29, Nudix loop 30–40, α1 41–53, β4 55–66, β5 68–79, loop 80–93, β6 94–99, loop 100–108, α2 110–123.
- **Topology:** a mixed sheet in the order β3–β2–β1–β4–β5. β1/β2, β2/β3 and β4/β5 are antiparallel hairpins, and β1 runs parallel to β4. α1 lies on one face of the sheet and α2 on the other. β6 is placed loosely at the β5 edge.
- **Most confident:** the β4–β5 hairpin (62–72, 63–71, 61–73), then β1–β2 (7–17, 8–16).
- **Least confident:** which residues the helices pack against, β6's pairing, and contacts at the catalytic Glu cluster.
- **Main alternative:** sheet order β2–β1–β3–β4–β5, with β1 parallel to β3. That would replace the β2–β3 and β1–β4 pairs with β1–β3 and β3–β4 contacts.
