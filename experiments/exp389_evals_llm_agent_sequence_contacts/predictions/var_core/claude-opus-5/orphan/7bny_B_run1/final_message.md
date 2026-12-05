Files written:

- `protein_36765b/protein_36765b_contacts.txt` (266 pairs)
- `protein_36765b/protein_36765b_script.py`

**Summary**

I did **not** recognise this as a specific protein or family. Nothing in it matches a fold I can name with confidence (I considered and rejected lipocalin, FABP, transthyretin, cupin, β-trefoil, discoidin, cyclophilin). So essentially none of the prediction is recall of a known structure; it is all derived from this sequence, plus generic β-sandwich priors.

Secondary structure (from 7-residue burial/β-moment profiles and Pro/Gly placement), assumed all-β: βN 4–9, β1 12–19, β2 24–31, (irregular 34–39), β4 41–46, β5 50–55, (61–66 short), β7 73–81, β8 85–92, (95–100 irregular), β10 102–110, β11 113–121, β12 128–137. Long loops 56–72 and 93–101.

Topology assumed: two all-antiparallel sheets stacked as a sandwich — sheet A order βN–β1–β2–β12–β11, sheet B order β4–β5–β7–β8–β10, with β2→β4 and β10→β11 crossovers. Registers were fixed by hydrophobic complementarity under a core-face parity constraint.

Most confident: the hairpin ladders 113–121/128–137 (F121–L133, V120–I134), 12–19/24–31 (I15–I28, F19–L24), 41–46/50–55, 73–81/85–92. Least confident: all cross-sheet packing pairs, the 34–39 and 95–100 segments, and the loop-hydrophobic placements of W35, W71, F98.

Main alternative: a jelly-roll (BIDG/CHEF) with β12 inserted mid-sheet between β2 and β5, which would keep the hairpins but swap most long-range partners — notably replacing the β2–β12 and β12–β7 ladders. Also, 33–45 could be an α-helix rather than strands, which would void the β4–β5 register.
