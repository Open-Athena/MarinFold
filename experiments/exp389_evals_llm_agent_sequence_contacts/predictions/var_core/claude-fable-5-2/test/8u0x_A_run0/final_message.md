Both files are written and the list passes the format checks (353 unique lines, i < j, j − i ≥ 6, sorted by score).

- `protein_731470/protein_731470_contacts.txt`
- `protein_731470/protein_731470_script.py`

**Summary**

- **Recognition:** I did not recognise the protein or its family. The N-terminal half loosely resembles a PH-like sandwich (seven strands then a helix); that is a weak guess that shaped only the low-ranked pairs. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** β1 5–11, β2 14–28, β3 32–42, β4 53–59, β5 65–70, β6 74–78, β7 85–90, αA 99–118, αB 120–126, β9 127–134, β10 137–142, αC 144–156, β11 164–168, β12 171–176, αD 177–186.
- **Topology:** an antiparallel meander β1–β2–β3–β4–β5–β6–β7, with β1/β7 closing the sandwich and αA packing on the core. The C-terminal part is two hairpins (β9/β10, β11/β12) packed by αC and αD.
- **Most confident:** hairpin registers β2/β3 (24–36, 25–35, 20–40), β11/β12 (165–174, 164–175), β9/β10 (130–141, 132–139) and β6/β7 (77–86, 75–88).
- **Least confident:** β4/β5 and β5/β6 registers, and every long-range pair (β1/β7, β3/β4, helix–sheet packing).
- **Main alternative:** 102–107 is an eighth strand before a shorter helix (lipocalin-like barrel), and 120–134 is all helix. That would remove the β9/β10 pairs and change the long-range sheet closure.
