I wrote the 471-pair list. It is a heuristic built by hand from secondary structure I assigned by eye. I did not recognise the protein, so the topology is a guess and the list is not checked against any structure.

**Files**
- `protein_116a9d/protein_116a9d_contacts.txt` (471 lines, "i j score", ranked)
- `protein_116a9d/protein_116a9d_script.py`

**Summary**
- **Recognition:** None. I could not confidently place this sequence in a family I remember, so nothing comes from memory of a specific fold. Everything comes from sequence periodicity, turn motifs (GKG, KAYG, DG, DDD) and generic packing rules. Scores are heuristic ranks, not probabilities.
- **Secondary structure (assigned):** residues 1–31 likely disordered. Strands at 33–40, 44–52, 57–62, 68–73, 121–125, 135–139, 144–148, 177–180, 184–188, 194–199 and 205–211. Helices at 75–86, 98–104, 110–118, 159–175, 216–229 and 235–247.
- **Topology assumed:**
  - The N-terminal four strands form an antiparallel β-meander, packed against helix 75–86.
  - The C-terminal part has a sheet made of antiparallel hairpins 177/184/194/205 and 135/144, with 121–125 weakly paired to 135–139.
  - In that part, strands 144–148 and 177–180 are linked by helix 159–175 into a parallel β-α-β unit, and helices 216–229 and 235–247 form an antiparallel helix pair lying on the sheet.
- **Most confident:** the hairpin pairs between adjacent strands (e.g. 33–50, 50–59, 61–68, 186–196, 196–208, 188–194) and the core of the C-terminal helix pair (221–244, 225–240).
- **Least confident:** helix-to-sheet pairs, the 121–125 pairing, the parallel 144/177 pairing, and anything involving residues 1–31.
- **Main alternative:** both regions could form one continuous sheet, for example with 68–73 next to the C-terminal strands. That would replace many helix–sheet guesses with cross-domain strand pairs. A one-residue shift in any hairpin register would also swap which face of the strands is buried.
