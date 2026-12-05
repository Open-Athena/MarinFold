I wrote both files, and the contact file has exactly 435 lines.

- `protein_3c5cb5/protein_3c5cb5_contacts.txt`
- `protein_3c5cb5/protein_3c5cb5_script.py`

**Summary**

- **Recognition:** I'm fairly confident (about 85%) this is a class I SAM-dependent methyltransferase with a Rossmann-like fold. The clues are motif I (VLDLGAGTG, 51–59), the acidic residue ending β2 (D78), "TGD" after β3, and motif II (FDAVVS). I can't name the specific protein. About 70% of the prediction comes from memory of this fold; the rest comes from hydrophobic periodicity in the sequence.
- **Secondary structure (estimated):**
  - N-terminal helices: αY 13–27, αZ 30–45
  - Strands and helices: β1 50–55, αA 59–69, β2 73–78, αB 80–91, β3 96–101, loop 102–111, β4 112–118, loop 119–127, αD 128–142, β5 145–151
  - Inserted lid: helices 157–176 and 178–190, possible short strand 191–196
  - C-terminal end: αE 197–208, β6 210–216, β7 219–228
- **Topology assumed:** a seven-stranded sheet in the order 3-2-1-4-5-7-6. All strands are parallel except β7, which runs antiparallel to its neighbours β5 and β6 (a β6–β7 hairpin). αA and αB sit on one face of the sheet; αD and αE sit on the other.
- **Confidence:** I'm most confident in the pairings between neighbouring strands (β1–β2, β2–β3, β1–β4, β4–β5) and in the β6–β7 hairpin. I'm least confident in contacts involving the N-terminal helices and the lid (157–196), and in exactly where SAM-site residues sit.
- **Main alternative:** the strand alignments could be shifted by ±1–2 residues, especially β5–β7 and β1–β4. Separately, the N-terminal helices could pack on the opposite face (against αD and αE). Either would change many mid-ranked pairs between helices and strands.

The scores are heuristic ranks, not calibrated probabilities.
