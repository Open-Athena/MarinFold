I wrote the files:

- `protein_4c435d/protein_4c435d_contacts.txt` (494 lines)
- `protein_4c435d/protein_4c435d_script.py`

**Summary**

- **Recognition:** I'm fairly confident (about 80%) this is a HAD-superfamily phosphatase of subfamily IA, which has a helical "cap" domain. I recognised it from its motifs: motif I `FDLDGVLTD` (D27/D29), motif II `VVSSS` (S153/S154), motif III `GKP` (K188) and motif IV `FED` (D213). I didn't recognise the exact protein. About 70% of the prediction comes from remembering this fold; the strand registers and helix faces come from sequence periodicity.
- **Secondary structure:** β1 20–27; cap helices 35–57, 67–75 (short), 78–95 and 115–127; helix 134–146; β2 147–154; helix 156–165; β3 167–174; helix 191–202; β4 205–213; helix 213–223; β5 224–231; helix 237–247; β6 249–254; C-terminal helix 255–260. I treated the His-tag (1–18) as disordered.
- **Topology:** a parallel sheet in the order 3-2-1-4-5-6, with the strands aligned on their C-terminal (active-site) ends. The helices after β1 and β2, plus the C-terminal helix, sit on one face; the other three core helices sit on the other face. In the cap, helix 35–57 runs antiparallel to helices 78–95 and 115–127.
- **Most confident:** pairs between neighbouring strands, and the active-site pairs D27–D213, K188–D27 and K188–S153.
- **Least confident:** helix-on-sheet pairs (I couldn't tell which strand face each helix covers), cap–core contacts, and the low-scoring filler pairs at the end. All scores are heuristic ranks, not probabilities.
- **Main alternative:** strand registers shifted by ±2, or β3 placed elsewhere. Either would change the sheet pairs involving β2/β3 and the helix–sheet assignments.
