I wrote both files. The contacts file has exactly 420 lines, all with i < j and j − i ≥ 6.

- `protein_7469ad/protein_7469ad_contacts.txt`
- `protein_7469ad/protein_7469ad_script.py`

**Recognition:** I think this belongs to the ferredoxin–NADP⁺ reductase (FNR) family, probably a siderophore-interacting-protein-type reductase. I'm fairly confident about the family and not sure about the subfamily. The motifs behind this are GQF (37–39), PFSIS (54–59, an RxYS-like motif), GxGxxP (113–119) and CGP (191–193). Most of the layout, roughly 70%, comes from my memory of the FNR fold. Strand registers and the side of each strand facing in were set from residue alternation in this sequence. The scores are heuristic ranks, not probabilities.

**Secondary structure (predicted):**
- FAD barrel strands: β1 10–17, β2 22–29, β3 38–45, β4 53–59, β5 65–71, β6 88–96; one helix at 77–85; possible extra strand at 2–8.
- NAD domain strands: 107–112, 132–140, 162–168, 186–191, 211–216.
- NAD domain helices: 119–128, 143–158, 193–207.

**Topology:** The FAD domain is modelled as an antiparallel barrel with neighbouring strands paired in sequence order, closed by β6 pairing with β1. The NAD domain is a parallel sheet in order 3-2-1-4-5, with helices packed on both faces. I also predicted a catalytic cluster linking S57, C191 and E216, plus W218 near F56.

**Confidence:** Highest for the β1–β2 and β4–β5 hairpins and the strand pairs in the NAD sheet. Lowest for the β1–β6 closure, the N-terminal segment, contacts between the two domains, and the hydrophobic pairs used to fill the end of the list.

**Main alternative:** If the NAD sheet is ordered 2-1-3-4-5 (flavodoxin-like), the 107–112/186–191 pairs would be replaced by 107–112/162–168 pairs.
