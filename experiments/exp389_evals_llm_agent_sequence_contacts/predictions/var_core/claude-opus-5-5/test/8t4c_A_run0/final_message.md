I wrote the ranked list of 279 pairs and the script that makes it. The list comes from a topology I assumed and placed by hand. I did not check it against any structure.

Files:
- `protein_fccd57/protein_fccd57_contacts.txt`
- `protein_fccd57/protein_fccd57_script.py`

**Recognition:** The CPSC motif, the cis-Pro loop (TPTT) and the strand/helix pattern mark this as a thioredoxin-fold protein of the TlpA/ResA type (membrane-anchored thiol-disulfide oxidoreductase). I'm fairly confident (about 80%) about the family. About 70% of the ranking comes from remembering the thioredoxin fold and lining it up with ResA. The rest comes from hydrophobic periodicity in the sequence.

**Secondary structure:** residues 1–17 disordered; βA 19–24; βB 28–33; β1 40–46; α1 52–66; β2 69–76; α2 82–92; β3 96–100; insert helix 102–110; β4 117–122; β5 125–131; α4 136–147.

**Topology:** Sheet order β3–β2–β1–β4–β5. β1/β2 and β2/β3 are parallel; β1/β4 and β4/β5 are antiparallel. α1 and α4 cover one face of the sheet; α2 and the insert helix cover the other. βA and βB form an N-terminal hairpin.

**Confidence (scores are heuristic ranks, not probabilities):**
- Highest: the β4–β5 hairpin, the β1–β4 and β1–β2 ladders, and C49/C52 against cis-Pro116.
- Lowest: where the N-terminal hairpin sits, the β2–β3 pairing, and the exact helix-to-sheet registers.

**Main alternative:** β3 may not pair parallel with β2, since α2 probably lies on the other face of the sheet. Instead, β3 could pair with the N-terminal hairpin or sit at the edge of β5. That would swap my β2–β3 pairs for βB/β3 or β5 edge pairs, and would move where the hairpin packs.
