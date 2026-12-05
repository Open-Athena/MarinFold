Output files:
- [protein_731470_contacts.txt](protein_731470/protein_731470_contacts.txt)
- [protein_731470_script.py](protein_731470/protein_731470_script.py)

**Summary**
I did not recognise a specific known protein or conserved enzyme family with confidence (only an N-terminal `GP` protease-tag remnant before Met3); ~90% of the prediction comes from sequence periodicity, burial, and turn geometry, and ~10% from general α+β packing rules. Assigned scores are heuristic ranks, not calibrated probabilities.

- **Secondary structure**: β1(6–15), β2(20–28), β3(35–42); β4(53–59), β5(65–70), β6(73–78), β7(84–90), edge segment(92–100), β8(103–107); P119-kinked α1(108–132); β9(137–142), α2(145–156), β10a(164–167)–β10b(172–175), α3(176–186).
- **Assumed topology**: A 3-layer β/β/α fold. Amphipathic antiparallel meander β1–β2–β3 (solvent outer face) packs against Face 1 of doubly-buried central sheet β9–β4–β5–β6–β7–β8 (antiparallel β4–β7 and β9–β4; parallel β7–β8), flanked by hairpin β10a–β10b. On Face 2, kinked α1 crosses diagonally from β8 to β9/β4, with α2 and α3 packing against α1, β9, and β10.
- **Confidence**: Highest in straight-across β-hairpin/meander rungs (including salt bridges K73–E90, D23–R41) and central core hubs (β1/β2–β5/β6/β7 and β5/β6/β7–α1); lowest in peripheral loop, segment(92–100), and outer-shell pairs.
- **Main alternative**: A Rossmannoid C-terminal placement where α1 bends back so β9 pairs parallel to β8 rather than antiparallel to β4, shifting β9/α2/β10/α3 long-range contacts from the β4/β5 flank to the β7/β8 flank.

