I wrote both files. The contact list has exactly 353 lines.

- `protein_731470/protein_731470_contacts.txt`
- `protein_731470/protein_731470_script.py`

**Recognition:** I did not recognise this protein or its family; it may be a viral protein, but that is only a guess. None of the prediction comes from memory of a known fold. It rests entirely on secondary structure inferred from the sequence (hydrophobic alternation, Pro/Gly loop signals) plus generic rules for how β-hairpins pair. The scores are heuristic ranks, not probabilities.

**Secondary structure assumed:** β1 5–12, β2 23–28, β3 34–41, β4 53–59, β5 65–70, β6 73–78, β7 84–89, β8 102–107, α1 109–117, α2 119–131, β9 138–142, β10 151–156, β11 163–168, β12 170–175, α3 177–186.

**Topology assumed:** a mostly antiparallel β-protein in which each strand pairs with the next one in sequence (meander-like): β2–β3, β4–β5–β6, β11–β12 and the β3–β4 link. I also added weaker β1–β2, β6–β7, β7–β8, β9–β10–β11 and β1–β12 pairings. The α1/α2 helix packs on the hydrophobic face of the central strands (β3–β8).

**Confidence:**
- Highest: pairs directly across tight hairpins, such as 26–36, 25–37, 59–65, 55–69, 164–174, 165–173 and 68–75.
- Lowest: contacts between the helix and the sheet, and the general hydrophobic pairs at the end of the list.

**Main alternative:** a β-sandwich or jelly-roll with Greek-key crossings. In that case β1, β8 and β9–β12 would pair with strands far away in the sequence instead of their neighbours. That would leave the hairpin contacts unchanged but make most of the long-range strand pairings wrong.
