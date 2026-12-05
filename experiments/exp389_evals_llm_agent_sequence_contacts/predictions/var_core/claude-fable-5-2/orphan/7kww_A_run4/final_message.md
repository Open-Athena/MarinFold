The prediction is written: 118 ranked pairs, all with i < j and j − i ≥ 6, no duplicates.

**Files**
- `protein_542cc3/protein_542cc3_contacts.txt`
- `protein_542cc3/protein_542cc3_script.py`

**Summary**
- **Recognition:** I did not recognise the protein. It loosely resembles small β-barrel families (HypC-like, AbrB-like), but none convincingly, so essentially nothing comes from memory of a fold. The prediction is from sequence pattern: Gly turns and hydrophobic alternation.
- **Secondary structure:** β1 2–12, β2 15–24, β3 27–34, β4 37–44, short β5 47–51, C-terminal helix 52–62.
- **Topology assumed:** an antiparallel meander β1-β2-β3-β4 with tight turns at D13-G14, N25-G26 and E35-T36, and β5 as an edge strand beside β4. One sheet face is hydrophobic (V5, L9, Y18, Y20, A22, I24, V27, I29, I31, F40, I44), with the helix (V54, I57, M61) lying across it.
- **Most confident:** cross-strand pairs of the two Gly-turn hairpins: 20–31, 9–18, 18–33, 22–29, 10–17, 17–34.
- **Least confident:** helix–sheet and β5 contacts (e.g. 40–54, 31–57, 20–61), which are placement guesses.
- **Main alternative:** Q6-G7 and Q38-G39 are turns, giving an SH3/OB-like barrel. That would replace the 5–22, 6–21, 3–24 and 31–40, 27–44, 29–42 pairs with 34–43, 33–44, 3–10.

Scores are heuristic ranks from a weighted mixture of these register models, not calibrated probabilities.
