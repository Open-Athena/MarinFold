Files written:

- `protein_578de4/protein_578de4_contacts.txt` (230 lines, validated: i<j, j−i≥6, no duplicates, monotonically decreasing scores)
- `protein_578de4/protein_578de4_script.py`

**Summary**

Family: I recognised the cysteine signature C3 … C22-x3-C26 …(42)… C69-x-C71 …(47)… C119 as the NPC2 / Der p 2 **ML domain (β-cup / lipid-binding)** pattern, with disulfides a–f, b–c, d–e. Moderate confidence (~60%) — spacing and length fit, sequence identity is low. Only one thing comes purely from memory: the C3–C119 disulfide (rank 1). Everything else comes from this sequence's hydrophobic periodicity.

Strands (buried face in brackets): S1 4–9 [4,6,8], S2 11–18 [12,14,16], S3 24–31 [25,27,29], S4 44–52 [45,47,49,51], S5 55–62 [56,58,60], S6 72–82 [76,78,80], S7 89–96 [89,91,93,95], S8 107–113 [108,110,112], S9 116–121 [117,119]. No helices.

Topology: closed up-and-down antiparallel sandwich; sheet A S1-S2-S3-S4-S5, sheet B S6-S7-S8-S9, seams at S5/S6 and S9/S1 (S9∥S1, the single parallel pair, stapled by C3–C119). Facing: S1~S9, S2~S8, S3~S7, S4~S6. Registers from tight turns (10–11, 53–54, 114–115) plus buried-face parity; all three long loops (32–43, 63–71, 97–106) then fall at one end — the open end of a β-cup, a good consistency check.

Most confident: the S6–S7–S8 ladders (91-112, 93-110, 76-95, 78-93, 95-108) and S5–S6 (56-80, 60-76). Least confident: the S1/S2 register (a 3:5 turn was forced by parity over the obvious 2-residue turn), the 24–43 region, and all loop contacts.

Main alternative: flattening the barrel at S4/S5 instead of S5/S6, which would swap the cross-sheet set to S1-S8, S2-S7, S3-S6. A larger risk is that this is a jellyroll rather than a meander, which would scramble all cross-sheet pairs while leaving the hairpin ladders intact.
