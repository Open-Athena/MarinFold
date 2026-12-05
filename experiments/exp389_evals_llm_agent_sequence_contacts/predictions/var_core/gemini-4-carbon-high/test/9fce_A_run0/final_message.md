s a Class I Rossmann-fold SAM-dependent methyltransferase, mapped its secondary structure elements and buried faces from sequence periodicity, and started a 3D steric relaxation test; waiting briefly for it to finish before ranking the contact list.
I have built and sterically relaxed the 3D Class I Rossmann methyltransferase model, confirming tight side-chain packing across the 7-stranded mixed sheet and flanking helices. Next, I will generate and validate the final ranked contact predictions and script in `protein_3c5cb5/`.
- [protein_3c5cb5_contacts.txt](protein_3c5cb5/protein_3c5cb5_contacts.txt)
- [protein_3c5cb5_script.py](protein_3c5cb5/protein_3c5cb5_script.py)

I recognised this sequence with near-certainty (>99%) as a Class I Rossmann-fold S-adenosylmethionine-dependent methyltransferase (from canonical Motifs I–V: 51-VLDLGAGTG, 74-VVLVD, 102-GDL, 113-FDAVVS, 141-LRPGGVFV), though not a specific PDB entry. Roughly 60% of the prediction comes from memory of this conserved fold and 40% from sequence amphipathicity, capping motifs, and active-site histidine clustering; assigned scores are heuristic ranks, not calibrated probabilities.

Secondary structure: N-terminal helices alphaZ0 (4–15), alphaZ1 (19–27), alphaZ2 (30–45); strands beta1 (50–55), beta2 (73–78), beta3 (97–102), beta4 (113–118), beta5 (146–153), beta6 (191–196), beta7 (221–229); core helices alphaA (60–69), alphaB (80–88), alphaD (131–142), alphaE (179–190); active-site/lid helices alpha4cap (120–127), alphaCap1 (159–165), alphaCap2 (168–177), and beta6–beta7 hairpin alphaF (197–207)–alphaG (209–219).

Assumed topology: a central 7-stranded mixed sheet ordered 3-2-1-4-5-7-6 (all parallel except antiparallel beta7), flanked by alphaB/alphaA/alphaZ2/alphaZ1 on one face and crossover loop 103–110, alphaD, and alphaE on the opposite face, with lid helices over the SAM/substrate cleft.

Confidence is highest in core cross-strand pairs (beta1–beta2, beta1–beta4, beta4–beta5, beta5–beta7) and alphaA/alphaB/alphaD–sheet packing, and lowest in N-terminal (1–15) and inter-cap contacts. The main alternative topology places the entire cap before alphaE (197–207) with beta6 at 211–216, shifting beta6–beta7 and lid contacts while leaving the beta3–beta2–beta1–beta4–beta5–beta7 core intact.

