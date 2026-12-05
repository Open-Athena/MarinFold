rison and launched [protein_fef4d8_script.py](protein_fef4d8/protein_fef4d8_script.py) to generate and rank the 384 predicted side-chain contacts; waiting for it to finish.
I refined [protein_fef4d8_script.py](protein_fef4d8/protein_fef4d8_script.py) to tighten helix-face orientation filtering, account for longer C-beta reach in lateral inter-helical salt bridges, and calibrate long-range pair weighting, and re-launched it; waiting for completion.
- Contacts file: [protein_fef4d8_contacts.txt](protein_fef4d8/protein_fef4d8_contacts.txt)
- Generation script: [protein_fef4d8_script.py](protein_fef4d8/protein_fef4d8_script.py)

Residues 1–3 (`GSH`) are a cloning scar. I did not recognise a specific known protein; with moderate (~60%) confidence, `H63LFH66`, `C145SLCP`, `DPGWPAFM`, and the Trp-rich helix resemble a circularly permuted MOB-like `Cys2His2` zinc-binding bundle. Roughly 25% of the prediction comes from memory of that fold and 75% from sequence amphipathicity, Schellman/Proline caps, linker constraints, and internal repeat similarity (4–91 vs 92–202). Scores are heuristic ranks, not calibrated probabilities.

Secondary structure (all-alpha, no strands): H1 (5–21), H2 (27–50), H3 (58–73), H4 (79–89), H5 (92–113), H6 (116–135), cap helix Hc (157–163), and P184-kinked H7 (165–191).

Assumed topology: a `DN-UP-DN-UP-DN-UP-DN` bundle where central H4 (upper) and H7b (184–191, lower) are encircled counterclockwise by antiparallel hairpins H1–H2, H2–H3, H5–H6, and H7a, uniting H3 (`H63,H66`) with `C145,C148` and Hc at the zinc pole.

Most confident: tight antiparallel hairpin rungs (H5–H6, H2–H3 including `C49–C58`, H1–H2), H5/H6–H7 core/salt-bridge pairs, and `H63/H66–C145/C148` metal coordination. Least confident: multi-way H4 azimuthal contacts, H1-to-Repeat-2 packing, and C-tail/loop pairs.

Main alternative: an inverted-$C_2$ repeat bundle (`DN-UP-DN-DN-UP-DN-UP`), preserving intra-repeat H1–H3 and H5–H7 contacts while separating `H63/H66` from `C145/C148` (forming a local `C49/C58/H63/H66` site) and inverting inter-repeat registers.

