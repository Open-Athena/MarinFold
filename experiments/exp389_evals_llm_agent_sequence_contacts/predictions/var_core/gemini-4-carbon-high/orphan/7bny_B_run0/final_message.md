Completed secondary-structure and topology determination: the 140-residue sequence comprises two homologous `β–α–β–β` (SHS2/GyrI-like) modules (`1–56` and `67–140`) forming a 6-stranded all-antiparallel β-sheet (`β2–β3–β1–β4–β6–β5`) backed by three helices (`α1`, linker helix `αL`, and `α2`) with a histidine/glutamate (`ETH`) active-site cleft on the concave face. Next, I will model the 3D residue geometry and side-chain orientations to score and rank the top 266 side-chain contacts.
Ranked the 266 predicted side-chain contacts by combining antiparallel β-ladder geometry, 3D amphipathic helix-to-sheet packing, active-site cleft pairs, and degree regularization. Next, I will write the self-contained generator script and output file in `protein_36765b/` and validate all formatting constraints.
- [protein_36765b_contacts.txt](protein_36765b/protein_36765b_contacts.txt)
- [protein_36765b_script.py](protein_36765b/protein_36765b_script.py)

- **Family:** No exact sequence match recognised, but ~80% confident in a duplicated SHS2/GyrI-like α+β fold (related to VOC metalloenzymes) from tandem repeats (`1–56`, `67–140`), dual `ETH` motifs (`37–39`, `122–124`), and nine histidines. Roughly 40% comes from fold memory and 60% from sequence periodicity and register alignment; scores are heuristic ranks, not calibrated probabilities.
- **Secondary structure:** N-strap `1–11`, `β1` `12–21`, `α1` `24–31`, `β2` `33–44`, `β3` `49–56`, linker `57–69`, `αL` `70–81`, `β4` `84–96`, `α2` `101–115`, `β5` `117–125`, `β6` `128–139`.
- **Topology:** Curved all-antiparallel sheet `β2(↑)–β3(↓)–β1(↑)–β4(↓)–β6(↑)–β5(↓)`, with `α1`, `αL`, and `α2` packing on the convex core face and active-site His/Glu/Asp clusters on the concave cleft.
- **Confidence:** Highest in `β5–β6` and `β1–β3` ladders (`F121–L132`, `L17–F53`, `F19–I51`, `L16–L54`, `H124–D131`) and core helix–sheet contacts (`F29–F53`, `W107–L132`); lowest in cap/linker and rim pairs.
- **Alternative:** An uncrossed VOC-like barrel (`β1–β2–β3–β4–β5–β6`), preserving hairpins and helix–sheet cores while shifting `β1–β3`, `β4–β6`, and `β1–β4` contacts to `β1–β2`, `β4–β5`, `β3–β4`, and `β1–β6`.

