Files:
- `protein_fba9bc/protein_fba9bc_contacts.txt` (220 pairs)
- `protein_fba9bc/protein_fba9bc_script.py`

**Summary**

I recognised the family, not the exact protein: a **2/2 (truncated) haemoglobin, group I**, like cyanobacterial GlbN / mycobacterial HbN. Confidence ~75%, from the `LYExLGG` opening and the diagnostic `GG-x-x-Y-x-G-x-x-M-x-EAH` mid-sequence motif, with **H68 as the proximal HisF8**. Fold memory supplied the topology; registers, buried faces and ranking came from this sequence's own Gly/Pro punctuation and helical-wheel periodicity.

Secondary structure: A 2–6, B 10–26, CD loop 27–36, E 37–51, Gly/Pro-rich EF loop 52–63, short F 64–73 (His68), G 76–93, H 97–115.

Topology assumed: all-α 2-on-2 sandwich. B antiparallel to E (distal layer), G antiparallel to H (proximal layer); B lies in the G/H groove, so B/G, B/H and G/H are all interfaces, E packs on B and grazes H. Chain directions set by loop lengths (B down, E up, G up, H down). Registers from hydrophobic matching: B/E i+j≈61, B/G i+j≈103, G/H i+j≈192.

Most confident: the G/H and B/G core pairs (20–82, 85–109, 82–109, 89–102, 85–105) and B/E (12/15–48, 19–41/44). Least confident: everything involving the A arm, the F segment and the loops; scores are heuristic ranks, not probabilities.

Main alternative: the proximal layer flipped, so E packs on G rather than H. I hedged ~25 E/G pairs into ranks 190–220.
