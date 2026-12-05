I wrote 190 ranked contacts to the output file, and I recognised the fold. Nothing was checked against a structure, so the accuracy is unknown.

- `protein_b7fb7f/protein_b7fb7f_contacts.txt` (190 lines)
- `protein_b7fb7f/protein_b7fb7f_script.py`

**Recognition:** This is an immunoglobulin V-set domain (antibody/TCR-like variable domain), and I'm fairly confident of that. The tell-tale motifs are the B-strand Cys15, the "VHWFRQ" Trp25 in strand C, and "EDSGKYYC80" in strand F, which lines up with the antibody V-domain Asp86 and Tyr-Tyr-Cys92. I don't know the exact protein. About 60% of the ranking comes from memory of the V fold (the strand registers, the disulfide, the Trp packed under it, the Arg27–Asp74 salt bridge). The rest comes from inside/outside alternation scored on a crude two-sheet model built in the script.

**Secondary structure (approximate):** A 2–7, B 10–18, C 22–29, C′ 34–41, C″ 43–48, D 51–58, E 61–68, F 75–85, G 89–99. The loops are CDR1 19–21, CDR2 41–50 and CDR3 84–89.

**Topology:** Two antiparallel sheets: ABED and GFCC′C″. Cys15–Cys80 links B to F across the sandwich. Buried residues: V11/I13/C15/L17 (B), V63/L65/V67 (E), Y54/A56 (D), V23/W25/R27 (C), L37 (C′), Y78/C80/M82 (F) and Y96/V98 (G).

**Confidence:** Highest for 15–80, then 25–80, 25–37, 13–78, 15–63 and 13–65. Lowest for contacts involving the A and G strands and the loops (F70, V5, the CDR3 residues), and for the hydrophobic cluster on the outer face of the GFCC′ sheet (F26, F36, Y79, L81, F90).

**Main alternative:** G could be shifted by one or two residues, which matters because of the P93 bulge. Or A could pair with G (A′) instead of B. Either would mainly change the contacts involving residues 3–7 and 90–98.
