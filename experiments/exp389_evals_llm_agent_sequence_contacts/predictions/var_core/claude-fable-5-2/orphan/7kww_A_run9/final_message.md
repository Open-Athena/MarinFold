Files (118 lines, format validated):
- `protein_542cc3/protein_542cc3_contacts.txt`
- `protein_542cc3/protein_542cc3_script.py`

**Summary**

- **Recognition:** Not recognised. Motifs weakly recall GroES and BMC-domain proteins, but I did not trust either, so the prediction comes from sequence pattern, not memory. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–11, β2 15–24, β3 27–31, β4 34–38, β5 40–44, β6 47–51, C-terminal helix 53–62.
- **Topology assumed:** an all-antiparallel meander β1-β2-β3-β4-β5-β6 with tight turns (DG 13–14, NG 25–26, KD 32–33, G39, PS 45–46), curled into a small barrel with β6 pairing back onto β1. The buried face is V5/L9, Y18/Y20/A22/I24, V27/I29/I31, I34, F40/I44, I47/I49. The helix (V54/I57/M61) packs outside against F8/F10/F23.
- **Most confident:** the β2–β3 hairpin (20–31, 22–29, 18–31, 20–29) and the β5–β6 hairpin (42–49, 40–51).
- **Least confident:** the β1–β2 register (both 9–18 and 8–18 are listed as a hedge), the β4–β5 register, and all long-range guesses (β1–β6 closure such as 9–47, helix packing such as 8–57).
- **Main alternative:** a two-sheet sandwich (β1-β3 against β4-β6) with the helix covering the β1–β3 face. This would replace the β3–β4 ladder and β1–β6 pairs with inter-sheet contacts such as 20–44 and 29–49.
