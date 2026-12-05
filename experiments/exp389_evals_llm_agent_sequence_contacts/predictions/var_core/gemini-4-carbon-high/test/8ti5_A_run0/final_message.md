Running the 3D secondary-structure docking verification script; I will analyze the contact geometry once it finishes.
Running the vectorized helix-sheet contact check; I will review the output once it finishes.
Verifying the updated helix orientations and ranked contact list; I will proceed to final validation once this finishes.
- [protein_3e3875_contacts.txt](protein_3e3875/protein_3e3875_contacts.txt)
- [protein_3e3875_script.py](protein_3e3875/protein_3e3875_script.py)

### Summary
Residues 1–4 (`SGSG`) form an N-terminal tag, and residues 5–134 are unambiguously a eukaryotic profilin (>99% certainty from conserved motifs `SWQSYVD`, `DGAVWA`, `GGIHLGGEKY`, `RGRKG`, and `VVEKLGDYLKANNY`). Roughly 70% of the prediction comes from memory of the profilin fold, and 30% from sequence amphipathicity, hairpin-turn stereochemistry, and side-chain orientation; all scores are heuristic ranks, not calibrated probabilities.

- **Secondary structure:** $\alpha_1$ (5–16), $\beta_1$ (20–28), $\beta_2$ (32–38), $\alpha_2$ (47–58), $\alpha_3$ (61–66), $\beta_3$ (68–71), $\beta_4$ (74–81), $\beta_5$ (84–88), $\beta_6$ (93–100), $\beta_7$ (103–111), $\alpha_4$ (117–134).
- **Topology:** 7-stranded all-antiparallel $\beta$-sheet ordered $\beta_2$–$\beta_1$–$\beta_7$–$\beta_6$–$\beta_5$–$\beta_4$–$\beta_3$, with $\alpha_1$ and $\alpha_4$ packed antiparallel on the back (polyproline-binding) face and $\alpha_2$–$\alpha_3$ crossing the front (actin-binding) face.
- **Confidence:** Most confident in buried core/polyproline-pocket pairs (`W6–Y134`, `Y9–W34`, `I53–L105`, `L95–L125`, `L104–L129`) and direct cross-strand pairs (`I69–Y76`, `I79–L85`, `V86–L95`, `I25–L105`); least confident in loop, diagonal, and peripheral surface tail pairs (ranks >135).
- **Main alternative:** A two-residue $\beta_1$–$\beta_7$ register shift (or 5-strand PAS-like sheet treating short $\beta_3$/$\beta_5$ as loops), which would shift $\beta_1$–$\beta_7$ pairs by $\pm 2$ and rewire $\beta_3$–$\beta_5$ ladder contacts.

