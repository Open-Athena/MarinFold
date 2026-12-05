I wrote the 190-pair list and the script that makes it. All lines have i < j and j − i ≥ 6. The list is sorted by score, though tied pairs may not be in a strict order.

- `protein_b7fb7f/protein_b7fb7f_contacts.txt`
- `protein_b7fb7f/protein_b7fb7f_script.py`

**Summary**

- **Recognition:** This is an immunoglobulin V-set domain, possibly from a T-cell receptor or V-like receptor. The clues are the Cys15…Cys80 pair, "VHWFRQ" (the conserved Trp in strand C), "DSGKYYC" and "TFGK" (start of strand G). I'm confident about the family but not the exact protein. About 70% of the list comes from my memory of how V domains pack; the rest comes from inward/outward periodicity in the sequence.
- **Strands:** A′ 2–6, B 10–17, C 23–28, C′ 34–40, C″ 43–47, D 50–56, E 62–68, F 74–84, CDR3-like loop 85–89, G 90–99. No helices.
- **Topology:** A β-sandwich of two sheets, ABED and A′GFCC′C″. Neighbouring strands run antiparallel, except A′ with G, which is parallel. B lies over F (joined by the disulfide) and E lies over C.
- **Most confident:** the disulfide 15–80; Trp25 with 80, 15 and 37; the core pairs 13–65, 11–67, 13–78, 23–82 and 54–65; the 26–79 and 26–36 pairs on the face where a partner domain would normally pack.
- **Least confident:** the exact register of the G strand (Y78 with Y96 vs Q94), the A′ and C″ edge strands, and pairs in the CDR3 loop. Everything past rank ~92 is filler made from looser distances in my model.
- **Main alternative:** If the G strand register is shifted by two residues, about 10 pairs between F/G and A′/G would change. A different C″/D arrangement would mainly change pairs involving 35–56.

Scores are heuristic ranks, not calibrated probabilities.
