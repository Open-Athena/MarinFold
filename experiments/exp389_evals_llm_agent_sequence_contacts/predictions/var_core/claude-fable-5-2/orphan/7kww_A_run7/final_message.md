Both files are written; the contact list has exactly 118 unique lines, all with i < j and j − i ≥ 6.

- `protein_542cc3/protein_542cc3_contacts.txt`
- `protein_542cc3/protein_542cc3_script.py`

**Summary**

- **Recognition:** not recognised. I noted only a faint, unreliable resemblance to PTS EIIA-Glc and did not use it. The prediction comes from sequence pattern plus generic small-barrel geometry; scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–11, β2 16–24, β3 27–37 (kinked at 32/33), β4 40–44, β5 47–51, C-terminal helix 53–61.
- **Topology assumed:** an all-antiparallel meander folded into an SH3-like barrel.
  - Turns: DG (13–14), NG (25–26), VQG (37–39), PS (45–46).
  - Sheet I is β1–β2–β3(27–32); sheet II is β3(33–37)–β4–β5.
  - Buried faces: V5, L9, Y18, Y20, A22, I24, V27, I29, I31 against I34, T36, F40, Q42, I44, I47, I49.
  - The helix (V54, I57, M61) covers F8, F10, F23 on the outside of sheet I.
- **Most confident:** cross-strand hairpin pairs 20–31, 9–18, 22–29, 6–21, 42–49, 40–51.
- **Least confident:** inter-sheet core pairs (e.g. 5–40, 29–49, 20–34) and all helix contacts.
- **Main alternative:** a one-residue register shift at the VQG turn (34–43 instead of 34–42), and the helix packing on sheet II (I43) instead of sheet I. Either would change most of the β3–β4 and helix pairs.
