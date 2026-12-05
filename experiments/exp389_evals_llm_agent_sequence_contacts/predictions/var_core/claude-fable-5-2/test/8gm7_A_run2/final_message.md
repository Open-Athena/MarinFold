**Files** (in `protein_bc2093/`)
- `protein_bc2093_contacts.txt` — 323 lines, format checked
- `protein_bc2093_script.py`

**Summary**

- **Recognition:** No specific protein recognised. I think it is a PH-like domain (moderate confidence): residues 20–34 and the C-terminal "EEF" helix resemble my memory of Akt's PH domain. Memory supplied only the fold-level topology; hairpin registers come from sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 10–15, β2 19–25, β3 29–34, β4 37–43, α1 48–58, α2 62–70, β5 77–83, β6 98–103, β7 109–116, β8 119–127, β9 132–137, β10 142–150, C-terminal helix 153–169.
- **Topology:** All antiparallel. Sheet 1 is the meander β1–β2–β3–β4; sheet 2 is the meander β6–β7–β8–β9–β10, with β10 pairing back onto β1 to close the sandwich. The C-terminal helix caps it, with F161 inserted near β1/β2/β10. α1/α2 form a helical hairpin on the outer face of sheet 1.
- **Most confident:** tight-turn hairpins β2/β3 (KDG), β3/β4 (DG), β7/β8 (NG), e.g. 24–31, 32–39, 23–32, 22–33, 114–121.
- **Least confident:** inter-sheet core pairs, β5 placement, α1/α2 packing, β1–β10 register.
- **Main alternative:** PH strands 5–7 are β5/β6/β7, so β7 (not β10) pairs with β1 and β8–β10 form an inserted hairpin unit; this changes the β1 partner and the helix and core contacts.
