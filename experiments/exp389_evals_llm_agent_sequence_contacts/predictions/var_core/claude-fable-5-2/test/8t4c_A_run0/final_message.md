The contact list and its script are written; the list has exactly 279 unique pairs in the required format, and nothing was checked against a structure.

- `protein_fccd57/protein_fccd57_contacts.txt`
- `protein_fccd57/protein_fccd57_script.py`

**Summary**

- **Recognition:** TlpA/ResA-like thiol-disulfide oxidoreductase (thioredoxin fold, CxxC at C49/C52, cis-Pro116). Fairly sure of the family; roughly 80% of the prediction comes from memory of that fold, the rest from sequence periodicity. Scores are heuristic ranks, not probabilities.
- **Secondary structure:** N-terminal hairpin 19–23/28–32; βA 38–45; α1 50–66; βB 69–76; insert helix 80–91; insert strand 95–99; helix 102–110; βC 117–122; βD 125–131; α4 135–147.
- **Topology:** sheet order βins–βB–βA–βC–βD. βA/βB/βins are parallel; βC is antiparallel to βA; βC/βD form a hairpin. α1, α4 and the insert helix sit on one face; helix 102–110 lies across the other.
- **Most confident:** the βA–βB ladder (i, i+31; e.g. 42–73, 41–72) and the βA–βC ladder (i+j=163; e.g. 44–119, 43–120), then α1/α4 packing on the sheet.
- **Least confident:** N-terminal hairpin placement, insert helix/strand contacts, and the βC–βD register.
- **Main alternative:** βC–βD with a two-residue turn (i+j=247 instead of 246), which flips which βD face meets α4. A one-residue shift of βA–βC would invalidate that ladder and its helix contacts.
