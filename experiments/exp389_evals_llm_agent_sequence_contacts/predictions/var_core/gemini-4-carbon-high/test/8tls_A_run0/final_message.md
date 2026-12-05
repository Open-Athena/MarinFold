**Output Files**
- [protein_fba9bc_contacts.txt](protein_fba9bc/protein_fba9bc_contacts.txt) (`protein_fba9bc/protein_fba9bc_contacts.txt`)
- [protein_fba9bc_script.py](protein_fba9bc/protein_fba9bc_script.py) (`protein_fba9bc/protein_fba9bc_script.py`)

**Summary**
I recognised `protein_fba9bc` with very high confidence (>95%) as a Group I 2-on-2 truncated hemoglobin (`trHbN`/`Bac_globin` family), matching canonical 116-residue `trHbN` motifs without gaps (`G7–G8` AB hinge, `P27`/`Y33` C2–CD1, `G52–P56` EF turn, `Y59`, proximal `H68`/`M71`, and `G111` Schellman C-cap). Roughly 60% of the prediction (helix placement and heme-cleft separation) comes from memory of that fold and 40% from sequence amphipathic periodicity, side-chain size, and electrostatics; scores are heuristic ranks, not calibrated probabilities.

- **Secondary structure:** A-hook `2–6` (hinge `7–8`), Helix B `9–25`, `3_10` Helix C `26–32` (CD `33–36`), Helix E `37–51`, EF pre-F loop `52–63`, Helix F `64–71` (FG `72–74`), Helix G `75–91` (GH `92–96`), Helix H `97–110` (C-cap `111–116`).
- **Topology:** All-alpha 2-on-2 sandwich (no beta-strands): antiparallel/oblique `B–E` packs across the antiparallel `G–H` hairpin behind the heme, while distal `B/C/CD/E` and proximal `F/FG/H-cap` flank opposite heme faces and `A` caps `B/G/H`.
- **Confidence & alternative:** Most confident in core/pocket pairs (`F20–I82`, `I85–L102`, `Y78–L109`, `I12–L89`, `F20–V45`, `I19–I82`, `F48–Y59`); least confident in peripheral loop/Ala pairs past rank 150. An apo 4-helix bundle merging `F+G` keeps `G–H`/`B–G` contacts but collapses `F20/H23` onto `M64/H68/I113–114` and loses `Y33`/`Y59` pocket contacts.

