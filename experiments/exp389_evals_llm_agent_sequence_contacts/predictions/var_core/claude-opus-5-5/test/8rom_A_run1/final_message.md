I wrote the ranked list of 384 contacts and the script that generates it. The script ran, and it checks that every pair has i < j and j − i ≥ 6. Nothing has been scored against a structure, and the scores are heuristic ranks, not probabilities.

Files:
- `protein_fef4d8/protein_fef4d8_contacts.txt`
- `protein_fef4d8/protein_fef4d8_script.py`

**Recognition:** I think this is the PAPS-reductase-like domain of FAD synthetase (FAD1/FLAD1), an adenine-nucleotide α-hydrolase (ATP-pyrophosphatase) fold. The clues are the CVGFNGGKD P-loop, the GTRR motif and the PLLDW…DIW motif. I'm moderately sure (~70%). The fold type and strand order come from memory. Exact registers and helix placement come from sequence periodicity.

**Secondary structure:** α0a 7–20, α0b 25–45, β1 47–52, P-loop 53–57, αA 57–72, β2 80–86, αB 92–106, β3 107–112, αC 115–127, β4 129–135, a long loop 136–158 containing a CxxC pair, β5 158–163, αE 170–182, C-terminal segment 183–196.

**Topology:** a parallel five-strand sheet in the order 3-2-1-4-5. αA and αB sit on one face, with αE probably there too. αC and the N-terminal helical hairpin sit on the other face.

**Confidence:** Highest for the β1–β2 and β1–β4 strand pairs, then β2–β3 and the α0a/α0b hairpin. Lowest for the β4–β5 register (offset 28 or 29), the helix-to-strand mappings, and the guesses around the CxxC loop and C186.

**Main alternative:** αE and the N-terminal helices on swapped faces, or a different β5 register. This would mostly change the helix–sheet contacts ranked roughly 40–200. The strand pairs at the top of the list would stay the same.
