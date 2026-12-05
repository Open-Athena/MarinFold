I've written the ranked contact list (420 lines) and the script that produced it.

Files:
- `protein_7469ad/protein_7469ad_contacts.txt`
- `protein_7469ad/protein_7469ad_script.py`

**Summary**
- **Recognition:** I'm fairly confident (about 75%) this is a ferredoxin-NADP reductase-like (FNR-like) flavin reductase, perhaps a siderophore-interacting protein. The clues are the FxxGQ loop, an RxYS-like "HPFSIS" motif, the GxGxxP motif "GGIGITP" and the "CGP" motif. About 70% of the ranking comes from memory of that fold and 30% from the hydrophobic alternation in the sequence.
- **Secondary structure:**
  - FAD domain: β 2–8 (an N-terminal extension), β1 10–17, β2 22–29, β3 38–45, β4 53–59, β5 64–71, helix 76–86, β6 88–95.
  - NAD domain: β1 108–113, αA 118–127, β2 133–139, αB 143–157, β3 161–167, β4 186–191, αC 193–207, β5 211–216, C-terminal tail 217–221.
- **Topology assumed:** the FAD domain is an antiparallel barrel closed by β6 pairing with β1, with hairpins β1–β2 and β4–β5. The NAD domain has a parallel sheet in strand order 3-2-1-4-5. αA and αB sit on one face of that sheet and αC on the other.
- **Most confident:** the parallel pairs in the NAD sheet (e.g. 111–136, 110–189, 136–164, 190–215) and the two FAD hairpins.
- **Least confident:** the barrel closure, the placement of the N-terminal extension, the helix-to-sheet packing, and between-domain contacts at the active site (S57, C191, F220).
- **Main alternative:** a 2-1-3-4-5 sheet order. That would replace the β1–β4 pairs with β1–β3 pairs. A Greek-key arrangement of the barrel would also change the pairs between non-adjacent strands.

Scores are heuristic ranks, not probabilities.
