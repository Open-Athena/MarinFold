I mapped the 5-stranded Thioredoxin-fold beta-sheet register, active-site `C49-P50-S51-C52` / `cis-Pro116` geometry, and amphipathic helix packing on both faces of the sheet. Next, I will write the contact-generation script and produce the ranked list of 279 residue pairs.
I generated `protein_fccd57_script.py` and executed it to create `protein_fccd57_contacts.txt` with 279 ranked residue pairs. Next, I will validate all formatting constraints, check sequence-separation and residue-type statistics, and prepare the final summary.
- Contacts file: [protein_fccd57_contacts.txt](protein_fccd57/protein_fccd57_contacts.txt)
- Generation script: [protein_fccd57_script.py](protein_fccd57/protein_fccd57_script.py)

I recognised `protein_fccd57` with very high confidence (>95%) as an extracytoplasmic Thioredoxin-like thiol-disulfide oxidoreductase (CcmG/ResA/StoA subfamily) carrying an N-terminal pPROEX-HTa TEV-cleavage tag (`1-6`, `GIDPFT`). Roughly 65% of the prediction (fold topology, `C49-P50-S51-C52`/`cis-Pro116` active site, core sheet register) comes from memory of the Thioredoxin fold, and 35% from sequence periodicity, amphipathicity, and turn/bulge motifs; all output scores are heuristic ranks, not calibrated probabilities.

**Secondary structure:** tag/linker `1-9`; β0 `10-13`; β1 `17-23`; α1 `25-35`; β2 `39-46`; kinked α2 `49-66` (`Pro57` kink); β3 `70-78`; insertion helices α3a `80-92` and α3b `95-106`; pre-`cis`-Pro α3c `108-115`; β4 `117-122` (`cis-Pro116`); β5 `125-131` (`K127-D128` bulge); α4 `135-147`.

**Topology:** 6-stranded mixed sheet ordered `β0↓-β1↑-β3↑-β2↑-β4↓-β5↑` (`β1-β3-β2` parallel; `β0-β1`, `β2-β4`, `β4-β5` antiparallel), sandwiched between α2 and α4 (parallel on the back face) and α1, α3c, and the α3a-α3b cap (front face).

**Confidence:** Most confident in conserved core ladders (`F44-I119`, `F44-I75`, `L42-Y73`, `L42-I121`, `V43-I120`), active-site `C49/C52-P116`, and `α1/α2/α4`-sheet packing; least confident in contacts involving the `80-106` insertion and N-terminal `β0` (`10-13`).

**Main alternative:** `96-106` could form a protruding β-hairpin flap instead of α3b, altering internal `80-106` contacts while leaving the Thioredoxin core unchanged.

