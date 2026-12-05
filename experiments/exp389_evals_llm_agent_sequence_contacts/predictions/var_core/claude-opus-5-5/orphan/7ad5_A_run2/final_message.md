I wrote both files:
- `protein_578de4/protein_578de4/protein_578de4_contacts.txt` (230 lines)
- `protein_578de4/protein_578de4_script.py`

**Summary**

- **Recognition:** I did not recognise this as a specific protein. Its six cysteines (3, 22, 26, 69, 71, 119) suggest a disulfide-rich secreted β-protein, but it doesn't match RNase A or IL-17 as I remember them. Nothing here comes from memory of a known fold; it's all inferred from the sequence pattern. The scores are heuristic ranks, not probabilities.
- **Secondary structure (assumed):** β strands at 4–9, 12–17, 44–51, 55–61, 72–81, 89–96, 108–113 and 116–120. A weak amphipathic helix at about 29–38.
- **Topology:** an antiparallel β-meander running 44–51 / 55–61 / 72–81 / 89–96 / 108–113 / 116–120, made of three hairpins (turns at KG 52–53, 82–88 and NP 114–115). The strands are paired so their hydrophobic faces line up (e.g. I76–L93, W78–V91, V80–L89, M49–I56, L45–V60). The N-terminal hairpin and the helix pack against the other face of the sheet. The guessed disulfides are C3–C119, C22–C71 and C26–C69.
- **Most confident:** the pairs within the hairpins (45–60, 49–56, 76–93, 78–91, 80–89).
- **Least confident:** the disulfide guesses, the helix packing, and the N-terminal contacts.
- **Main alternative:** a jelly-roll β-sandwich, where hairpins from the two sheets interleave (e.g. A pairs with F, C with E). That would keep the hairpin contacts but replace most of the contacts I placed between neighbouring hairpins.
