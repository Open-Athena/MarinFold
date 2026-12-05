Output files:
- [protein_2afe93_contacts.txt](protein_2afe93/protein_2afe93_contacts.txt)
- [protein_2afe93_script.py](protein_2afe93/protein_2afe93_script.py)

**Summary**

I did not recognise the exact protein or specific family (`1–3 SNA` appears to be an N-terminal cleavage tag before Met4). The prediction is primarily driven by sequence periodicity, burial, and connector-length geometry (~75%), with ~25% from general structural memory of Rossmann-like folds. Assigned scores are heuristic ranks, not calibrated probabilities.

**Secondary structure:** β1 (11–15), α1 (18–31), β2 (34–39), α2a (40–47), α2b (53–68), β3 (70–74), basic Gly-rich loop L3 (75–85), α3 (86–99), β4 (103–108), L4 with short helix (109–128; helix 112–119), β5 (129–135), α5 (137–145), β6 (147–153), hairpin turn L6 (154–159), β7 (160–172).

**Assumed topology:** A 7-strand Rossmann-like α/β/α sandwich, `β3(+)–β2(+)–β1(+)–β4(+)–β5(+)–β6(+)–β7(−)` (β1–β6 parallel, β7 antiparallel with a P163 bulge). Right-handed crossovers place α1 and α2a/α2b on the back face and α3, L4, and α5 on the front face, burying β1/β3/β4 on both faces while exposing the polar back face of β5–β7.

**Confidence:** Most confident in local, topology-robust contacts (β5–β6, α5–β5/β6, β6–β7 hairpin, β1–α1–β2, α2b–β3, α3–β4); least confident in L3–L4 salt bridges, β7 registration past P163, and long-range flanking tails.

**Main alternative:** An N-terminal helical/α+β cap (1–68) packed onto a 5-strand sheet `β4(+)–β3(+)–β5(+)–β6(+)–β7(−)`, which would replace β1–β4, β2–β3, and α3–β1 contacts with direct parallel β3–β4 contacts.

