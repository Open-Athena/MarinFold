**Output files:**
- [protein_000550_contacts.txt](protein_000550/protein_000550_contacts.txt)
- [protein_000550_script.py](protein_000550/protein_000550_script.py)

**Summary:**
I did not recognise a specific known protein; ~85% of this prediction comes from sequence burial, amphipathicity, and turn patterns, and ~15% from general knowledge of Rossmann-like folds and `CxxCPG` metal knuckles (low family certainty, high local-structure confidence). Assigned scores are heuristic ranks, not calibrated probabilities.

**Secondary structure:** Strands S1(1–8), S2(60–66), S3(90–98), S4(133–137), S5(146–149), S7(225–230), S8(240–244), S9(249–255), S10(268–275); helices H1(16–30), H1b(34–41), H1c(51–57), H2a(69–78) plus extended E2b(79–86), H3a(102–112), H3b(119–130), H4a(155–162), H4(170–184), H5(188–198), H5b(215–224), H6(256–267).

**Topology:** A curved 9-stranded mixed sheet (`S3–S2–S1–S4–S5–S7–S8–S9–S10`), parallel across `S3||S2||S1||S4` and antiparallel across `S4–S5–S7–S8–S9–S10`. Right-handed crossovers place H1, H2a/E2b, H5, H5b, H6 on the front face and H3a, H3b, H4a, H4 on the back face (leaving S9–S10's polar back face solvent-exposed), with `C135, C168, C228, C231` coordinating a top-back metal/cofactor site.

**Confidence:** Highest in local antiparallel hairpins (`S8–S9`, `S9–S10`, `S7–S8`, `S4–S5`), `S1||S4`, and the `C135–C168–C228–C231` cluster; lowest in loop excursions (`34–57`, `199–214`) and exact helix-sheet registers.

**Alternative topology:** Treating `225–276` as a separate 4-stranded beta domain (with `188–194` as strand S6, or `S2–S3–S1–S4` strand order), replacing `S5–S7` ladder and `S1–S2` pairs with `S1–S3` and face-to-face interdomain contacts.

