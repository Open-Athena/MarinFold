I've written the 507-pair contact list and the script that generates it. The local hairpins are fairly reliable, but the long-range strand pairings are mostly guesses, so the top of the list is better supported than the rest.

**Files**
- `protein_4da4f5/protein_4da4f5_contacts.txt` (507 lines)
- `protein_4da4f5/protein_4da4f5_script.py`

**Summary**
- **Recognition:** This looks like a GH16 glycoside hydrolase (β-agarase/porphyranase-like, ConA-like β-sandwich), about 80% sure. Its GH16 motifs: WVLNKKASDEF (37–47), SKELFLYGYFEARLR, the catalytic strand LIDICE (145–150) and HVWGLDW…YIRLYIDG. About 40% of the prediction comes from memory of the family: which strands to use, and pairing the N- and C-terminal strands. The rest comes from the sequence pattern.
- **Strands:** 36–41, 55–59, 70–74, 76–81, 83–89, 104–109, 112–123, 129–135, 141–150, 166–170, 178–184, 187–193, 198–205, 209–215, 217–223, 226–235, 241–245, 255–265. I expect no real helices; residues 1–35 are the His-tag and an N-terminal extension.
- **Topology:** Two antiparallel sheets. Hairpins: 76–81/83–89, 104–109/112–123, 178–184/187–193 and a three-strand meander 198–223. The N-terminal strand pairs antiparallel with the C-terminal strand. The tentative concave (active-site) sheet holds 112–123, 141–150 and 209–215.
- **Confidence:** Most confident in the 198–215 and 209–223 hairpins and 106–115/107–114. Least confident in the long-range pairs (112–123 with 141–150, 141–150 with 209–215) and the hydrophobic background fill.
- **Alternative:** A different strand order in the two sheets, as in a classic jelly roll, would change most long-range pairs but leave the hairpins as they are.

Scores are heuristic ranks, not probabilities.
