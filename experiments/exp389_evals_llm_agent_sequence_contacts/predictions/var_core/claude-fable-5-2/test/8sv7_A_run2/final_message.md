Both files are written and the list is checked: exactly 524 unique lines, all with i < j and j − i ≥ 6.

- `protein_000550/protein_000550_contacts.txt`
- `protein_000550/protein_000550_script.py`

**Summary**

- **Recognition:** TANGO2 / DUF833 "NRDE" family (N-terminal Cys2, N25-R26-D27-E28), which I take to be Ntn-hydrolase-like, as in penicillin V acylase. I am fairly sure of the family, unsure of the exact topology. Roughly half the prediction (non-local pairings, active site) comes from fold memory; hairpin registers come from sequence pattern.
- **Secondary structure:** β1 2–8, β2 17–27, β3 36–40, β4 45–52, β5 60–66, β6 69–76, α1 90–98, α2 101–112, β7 119–126, β8 132–138, β9 145–149, β10 152–157, α3 163–184, α4 186–199, β11 224–230, β12 236–245, β13 249–256, β14 265–274.
- **Topology:** αββα sandwich, all antiparallel. Sheet I: β2-β1-β10-β11-β12-β13-β14. Sheet II: β6-β5-β9-β8-β7, with β3/β4 as an extra hairpin. α1/α2 cover sheet II; α3/α4 cover sheet I.
- **Most confident:** hairpin ladders β12–β13, β5–β6, β7–β8, then β1–β2 and β13–β14.
- **Least confident:** inter-sheet and helix–sheet packing, β10–β11, and the active-site cluster (C2, N75, N157, R165).
- **Main alternative:** β13 rather than β10 pairing with β1, or β4-β5-β6 forming a continuous meander; either would replace most non-local sheet contacts. Hairpin registers could also be off by one.

Scores are heuristic ranks, not calibrated probabilities.
