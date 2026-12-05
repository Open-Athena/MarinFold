I wrote both files. The contact list has exactly 255 lines (L = 134), with every pair satisfying i < j and j − i ≥ 6.

- `protein_3e3875/protein_3e3875_contacts.txt`
- `protein_3e3875/protein_3e3875_script.py`

**Summary**
- **Recognition:** I'm fairly sure (about 85%) this is a **profilin**. It is close to plant profilins such as Bet v 2, and residues 1–5 (SGSGS) look like a tag. Most of the prediction comes from my memory of the profilin fold, not from the sequence pattern. That includes the aromatic poly-Pro-binding cluster W6/Y9/W34/Y128/Y134, which corresponds to W3/Y6/W31/H133/Y139 in human profilin. The exact strand pairings and residue registers are my own estimates from the sequence.
- **Secondary structure:** α1 at 5–15; β1 at 21–26; β2 at 32–37; α2 at 44–59; β3 at 64–71; β4 at 74–81; β5 at 84–89; β6 at 94–100; β7 at 103–110; α3 at 116–133.
- **Topology:** a 7-stranded antiparallel sheet in the order β2-β1-β7-β6-β5-β4-β3, with β3 to β7 forming a meander. The N- and C-terminal helices run antiparallel to each other on one face of the sheet, and α2 sits on the other face.
- **Most confident:** the aromatic cluster (6–134, 6–34, 9–128, 34–128), the α1/α3 helix packing (14–122, 14–125, 10–129) and the hairpin ladders (24–34, 25–33, 98–105).
- **Least confident:** which helix contacts which sheet face, the α2–sheet contacts, the salt-bridge guesses, and the filler pairs at the end of the list. All scores are heuristic ranks, not probabilities.
- **Main alternative:** β2 lies next to β3 instead of β1 next to β7. That would remove the β1/β7 ladder (around 21–109 and 25–105) and add β2/β3 pairs (around 33–70).
