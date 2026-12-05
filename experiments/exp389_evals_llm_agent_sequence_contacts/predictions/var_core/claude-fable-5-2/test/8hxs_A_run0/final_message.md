Both files are written and the contact list passes the format checks (190 unique lines, i < j, separation ≥ 6, no glycine pairs).

- `protein_b7fb7f/protein_b7fb7f_contacts.txt`
- `protein_b7fb7f/protein_b7fb7f_script.py`

**Recognition:** I recognised an immunoglobulin V-type domain (antibody-VH / T-cell-receptor-V-like) with its N-terminal A strand missing; I can't name the specific protein. I'm fairly sure of the family from the Cys15…Trp25…"DSGKYYC"(Cys80)…"FG" motifs. Roughly 80% of the prediction is memory of that fold's strand registers and core, and the rest is sequence periodicity. Scores are heuristic ranks, not probabilities.

**Secondary structure (all β):** A′ 3–7, B 10–16, C 23–28, C′ 34–40, C″ 43–46, D 53–58, E 61–67, F 76–82, G 89–98.

**Topology:** a two-sheet sandwich with no helices. Sheet 1 is A′-B-E-D; sheet 2 is C″-C′-C-F-G. All pairings are antiparallel except A′–G, which is parallel. The Cys15–Cys80 disulfide links B to F.

**Most confident:** the disulfide 15–80, Trp25 packing on it (25–80, 25–15, 25–65, 25–37), ladder pairs 13–65, 11–67, 15–63, 54–67, 27–78, 26–79, and salt bridges 27–35, 27–74, 53–74.

**Least confident:** the C′–C″ hairpin register (residues 40–52), the two long loops between F and G and between B and C (residues 83–88, 17–22), and the A′–G pairing.

**Main alternative:** shifting the G strand register by one (Tyr97 buried instead of Tyr96), or A′ pairing with B instead of G. Either would change the contacts of residues 3–7 and 94–98 but leave the B/C/E/F core unchanged.
