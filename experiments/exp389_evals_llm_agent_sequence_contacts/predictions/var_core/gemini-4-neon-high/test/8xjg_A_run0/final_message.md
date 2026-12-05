refined 3D burial and crossing-angle optimization for the solenoid and compact bundle models; waiting for results.
Comparing all top topologies fairly with consistent helical crossing angles and hydrophobic burial penalties; waiting for the run to complete.
Running a multi-geometry 2-layer solenoid ensemble across crossing angles and inter-helix spacings to inspect the top consensus contacts; waiting for the script to finish.
Running `protein_21209f_script.py` to generate the Boltzmann-weighted contact rankings and write `protein_21209f_contacts.txt`; waiting for the run to complete.
Output files:
- [protein_21209f_contacts.txt](protein_21209f/protein_21209f_contacts.txt)
- [protein_21209f_script.py](protein_21209f/protein_21209f_script.py)

**Summary**
I did not recognise `protein_21209f` as a specific known protein or family (0% from fold memory); the prediction comes purely from sequence-only hydrophobicity, amphipathicity, and internal-repeat analysis (`LNDDDILAVLTKMVKQ`/`LTEEEVAALIEKAIAE`, `AAGRQDLADV`/`AAGMQDMGKV`, and tandem 17-residue `DMGKVxG` C-terminal repeats).

The sequence is all-alpha (1–3 `GSA` is likely a cloning scar) with seven helices: H1 (6–29), H2 (31–45), H3 (51–76), H4 (80–96), H5 (101–116), H6 (123–132), and H7 (140–153), linked by short Pro/Gly turns and hydrophobic-staple capping boxes (`L50–N51–DDD–I55`, `L100–T101–EEE–V105`).

I assumed a 2-layer left-handed tandem helical-hairpin (alpha-solenoid) topology: Layer A parallel down (H1, H3, H5, H7) packed antiparallel against Layer B parallel up (H2, H4, H6). Listed scores are heuristic ranks, not calibrated probabilities.

Most confident in topology-invariant sequential antiparallel hairpin contacts—especially H3–H4 (`L59–F95`, `R66–E88`, `V63–L92`, `V70–L81`, `Y73–L81`), H4–H5 (`M96–V105`, `L92–V105`), H5–H6 (`I113–M124`, `I109–L131`), and H6–H7 (`L131–M141`, `M124–V148`). Least confident in lower-ranked (>150) edge polar pairs and exact H1–H2 vertical register.

The main alternative is a closed globular 7-helix bundle surrounding the 360°-hydrophobic H2 segment (`32–39`) or a 4-helix (H1–H4) plus 3-helix (H5–H7) bundle; sequential hairpins would remain intact, while parallel solenoid contacts (H3–H5, H4–H6, H5–H7) would shift to ring-closing pairs (H1–H7, H1–H4, H2–H5/H6).

