I wrote both files. The contact file has exactly 507 lines, ranked by heuristic scores. The scores are not calibrated probabilities.

- `protein_4da4f5/protein_4da4f5_contacts.txt`
- `protein_4da4f5/protein_4da4f5_script.py`

**Recognition:** I'm fairly confident (about 80%) this is a GH16 glycoside hydrolase of the laminarinase/agarase type, with a β-jellyroll sandwich. Several family motifs line up: SDEF (44–47), GYFEARL (116–122), WxxxFWM (129–135), DFHVWGLDW (197–205), YIRLYIDG (209–216) and DYVRVWY (259–265). The usual catalytic E at 145 is replaced by L, so the enzyme may be inactive. I remember the family motifs but not the detailed strand order, so about 30% of the prediction comes from fold memory.

**Strands:** residues 1–12 are the His tag; strands at 37–41, 44–48, 53–58, 69–74, 77–80, 83–89, 99–110, 112–123, 128–136, 141–150, 164–170, 178–184, 187–192, 197–205, 208–215, 217–222, 229–236, 241–245 and 255–266. I predicted no helices.

**Topology I assumed:** all pairings are antiparallel. I used β-hairpins and meanders where loops are tight (69–89, 101–123, 197–222), weaker pairings for neighbouring strands with longer loops, and the N-terminal strand 37–41 next to the C-terminal strand 255–266.

**Most confident:** the tight hairpins 102–119, 198–215, 209–222 and 70–88.

**Least confident:** the pairing of the termini, a possible Cys bridge (84/149), and the generic cross-sheet hydrophobic pairs after rank about 200.

**Main alternative:** many of these neighbouring strands would instead cross between the two sheets, as in a true jellyroll. That would swap the longer-loop sequential pairs (122/129, 135/142, 170/178) for non-local pairs within each sheet.
