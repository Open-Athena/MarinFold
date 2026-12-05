**Files**
- `protein_fccd57/protein_fccd57_contacts.txt` (279 pairs, ranked)
- `protein_fccd57/protein_fccd57_script.py`

**Summary**

I recognised a **thioredoxin-fold thiol–disulfide oxidoreductase** (CxxC redoxin, tryparedoxin/Trx-like), with high confidence: active site C49-P50-S51-C52, cis-Pro loop T115-P116, conserved Y110 (≈ Trx Y70), G124/G132 (≈ Trx G84/G92). Aligning on *E. coli* thioredoxin gave a constant offset of +17 for residues 18–77 and +40 for 109–147, implying a ~23-residue insertion after β3 and an N-terminal extension (1–6 = "GIDPFT" tag remnant). Roughly 60% of the prediction is memory of the Trx fold; the rest is per-segment periodicity/amphipathicity analysis.

**SSEs:** β1 17–23, α1 26–36, β2 39–46, α2 49–66 (active site), β3 70–77; insertion α3 82–92, βi1 94–100, βi2 103–110; 70s loop 111–116, β4 117–122, β5 126–131, α4 136–147.

**Topology:** sheet order β1-β3-β2-β4-β5; β1/β3/β2 parallel, β4/β5 antiparallel; α1 (+α3) on one face, α2 and α4 on the other. Registers: β1↔β3 17↔70; β2↔β3 39↔70; β2/β4 i+j=163; β4/β5 i+j=248.

**Most confident:** β2–β4 and β2–β3 pairs (44-119, 42-121, 43-120, 44-75, 42-73), α2 core packing, C49/C52–cis-Pro loop. **Least confident:** everything in the insertion (82–110) and the N-terminal 1–16.

**Main alternative:** β3 could be 94–100 instead of 70–77 (insertion placed *before* β3). That would swap the 70–77 and 94–100 strand assignments and reroute ~40 mid-ranked pairs, while leaving the β2/β4/β5/α4 block unchanged.
