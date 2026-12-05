**Files**
- `protein_578de4/protein_578de4_contacts.txt` (230 pairs, ranked)
- `protein_578de4/protein_578de4_script.py`

**Summary**

I did **not** confidently recognise this protein. Composition is odd for a natural sequence (no Phe, only 2 Gly), consistent with a redesigned/variable core, which also defeats family recognition. I checked and rejected azurin (C3/C26 match but no Cu site), transthyretin, thioredoxin (the C69-S70-C71 motif sits right before a helix, tempting but unsupported elsewhere) and β-trefoils. There is a real ~19-residue internal repeat (1–19 ≈ 20–38, ~40% identical). Essentially **none** of the prediction comes from memory of a specific fold; it is built from the burial/periodicity scan.

**Elements** (hydrophobic-moment scan, 100° vs 180°): β1 4–16, β2 22–34, α 35–42, β3 44–52, β4 55–62, α 72–86 (strongly amphipathic: W73/I76/I77/V80/A83/Y84), β5 86–97, β6 106–113, β7 115–121.

**Topology assumed**: one mixed meander sheet, order β1-β2-β3-β4-β5-β6-β7, curled so β1/β7 close it; β1↑↓β2, β2∥β3 and β4∥β5 (βαβ crossovers), β3↑↓β4, β5↑↓β6, β6↑↓β7. Both helices lie antiparallel across the sheet. A C3–C119 disulfide is consistent with that closure.

**Most confident**: the three short-turn hairpin ladders (β3/β4, β6/β7, β5/β6) and the β1/β2 register i+j=39. **Least confident**: helix-A packing, the 62–71 loop contacts, and the β1/β7 closure.

**Main alternative**: a two-sheet β-sandwich (e.g. β1-β2-β5-β6 against β3-β4-β7) instead of one curled sheet. That would delete most β2/β3 and β4/β5 parallel pairs and replace them with long-range face-to-face pairs — note my list has only 32% of pairs at |i−j|≥24, below the ~75% stated for true contacts, which is itself evidence the meander assumption is too local.
