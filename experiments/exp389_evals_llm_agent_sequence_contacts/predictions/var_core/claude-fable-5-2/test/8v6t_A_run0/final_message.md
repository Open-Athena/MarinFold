Both files are written, and the contact list passes the format checks (327 unique lines, i < j, j − i ≥ 6, sorted by score).

- `protein_2afe93/protein_2afe93_contacts.txt`
- `protein_2afe93/protein_2afe93_script.py`

**Summary**

- **Recognition:** No specific protein recognised. The β/α alternation suggests a flavodoxin-like / TIR-like domain, with moderate confidence. The topology comes from memory of that fold; registers and burial come from the sequence pattern. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 9–15, αA 17–32, β2 33–39, loop 40–51, αB 52–67, β3 68–74, αC 86–100, β4 101–107, short αD 119–127, β5 129–135, αE 137–152, tail 153–172 uncertain.
- **Topology:** Parallel sheet, strand order 2-1-3-4-5. αA and αE cover one face; αB, αC and αD cover the other. Registers are β1–β2 offset 24, β1–β3 59, β3–β4 33, β4–β5 29.
- **Most confident:** Lateral strand pairs (F14–F38, F14–L73, L72–I105, V70–V103, V71–V104, V12–F36), then αA and αC packing on the sheet.
- **Least confident:** The 40–51 loop, αD, the C-terminal tail and surface salt bridges.
- **Main alternative:** β1–β3 shifted by one residue (offset 58). This flips which face β3, β4 and β5 residues point to, changing the β1–β3 and β4–β5 pairs and the helix partners. These pairs are included at lower rank.
