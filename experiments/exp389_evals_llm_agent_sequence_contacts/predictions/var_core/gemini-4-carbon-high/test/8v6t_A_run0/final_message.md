Output files:
- [protein_2afe93_contacts.txt](protein_2afe93/protein_2afe93_contacts.txt)
- [protein_2afe93_script.py](protein_2afe93/protein_2afe93_script.py)

Summary:
- **Recognition & fold memory:** Residues 1–3 (`SNA`) preceding `M4` are a TEV-protease cloning scar. I do not recognise a specific known protein (low certainty on exact enzyme subfamily), but moderately confidently (~75%) assign a Flavodoxin/Rossmannoid three-layer α/β fold; ~85% of the heuristic rank scores come from sequence amphipathicity and Pro/Gly boundaries, and ~15% from general α/β fold rules.
- **Secondary structure:** N-tail/scar 1–8; β1 (9–15), α1 (18–31), β2 (34–39), flap (40–52), α2 (53–68), β3 (69–74), Gly-rich loop (75–85), α3 (86–100), β4 (102–109), crossover/turn-helix (110–128), β5 (129–136), α5 (137–152), loop (153–164), β6 (165–172).
- **Assumed topology:** Six-stranded sheet ordered β2–β1–β3–β4–β5–β6, with β1–β5 parallel and edge strand β6 antiparallel; α1 and α5 pack on Face A, while α2, α3, and crossover 110–128 pack on Face B (leaving Face B of β5–β6 solvent-exposed).
- **Confidence:** Most confident in central cross-strand pairs (`F14–F38`, `L108–F135`, `F14–L73`, `V12–F36`, `L73–L108`) and tight helix–sheet pairs (`F21–F38`, `M25–F36`, `I93–I105`, `Y129–Y151`, `D35–R63`, `D109–Q136`); least confident in loop/flap contacts and β6 register.
- **Main alternative:** Canonical Rossmann order β3–β2–β1–β4–β5–β6 (with parallel β6), replacing β1–β3 and β3–β4 ladders with β2–β3 and β1–β4 and inverting β5–β6 pairings.

