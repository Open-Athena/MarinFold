Output files:
- [protein_578de4_contacts.txt](protein_578de4/protein_578de4_contacts.txt)
- [protein_578de4_script.py](protein_578de4/protein_578de4_script.py)

**Summary:**
I did not recognize a specific known protein; I infer a **parallel beta-solenoid** (moderate-high confidence) directly from sequence periodicity and general beta-solenoid packing rather than memory of a specific structure. Three tandem repeats cover the entire sequence at 15–20 residue spacing: 1–19 vs 20–38 (10/19 identical), `IIxR[LV]` at 41/56/76, and `xLxxSxPN` at 92/109.

- **Secondary structure:** Seven front beta-strands β1a(6–10), β2a(25–29), β3a(41–45), β4a(56–60), β5a(76–80), β6a(91–95), β7a(108–112) alternating with polar turns and back-side strands/anchors β1b(12–14), L37, β3b(48–51), β4b(69–73), β5b(81–84, L89), I102, and β7b(117–120); no long canonical helices.
- **Topology:** 7-rung parallel beta-solenoid (R1–R7 stacked sequentially). Parallel strands β1a–β7a form Sheet 1 (columns 0/2/4 buried; 1/3 solvent-facing), with antiparallel return arcs packing across the hydrophobic core.
- **Confidence (heuristic ranks):** Most confident in direct in-register Sheet-1 core stacks (`V91–W108`, `I41–I56`, `I56–I76`, `L93–L110`, `L45–V60`, `V6–V25`), `C3–C22`, and conserved ladders (`Q5–Q24`, `N99–N116`). Least confident in lower-ranked loop, corner-bulge, and skip-rung contacts.
- **Main alternative:** A 3.5-rung (~35-residue) two-sheet beta-arch (odd rungs parallel on Sheet A, even rungs parallel on Sheet B, or helical segments at 41–51/73–84), which would shift primary parallel contacts from `|i−j|=15–20` to `31–35` and make adjacent-rung contacts antiparallel.

