I wrote the 420 ranked pairs to the contacts file and the script that generated them.

- `protein_7469ad/protein_7469ad_contacts.txt` (420 lines, `i j score`)
- `protein_7469ad/protein_7469ad_script.py`

**Summary**
- **Recognition:** I think this is a ferredoxin‑NADP⁺ reductase (FNR)‑like flavoprotein reductase: an FAD‑binding barrel followed by an NAD(P) Rossmann domain. The clues are an RxYS‑like motif `HPFSIS` (54–59), a GPxG‑like turn `RAYGH`, the NAD loop `GGIGITP` (113–119) and a `YMCGP` motif (189–193). I'm fairly sure of the family (~75%), but I didn't recognise the specific protein. Most of the topology comes from memory of this fold; the exact strand pairings are guessed from loop lengths.
- **Secondary structure:** the barrel strands are β1 10–17, β2 22–29, β3 38–45, β4 54–59, β5 64–71 and β6 88–94, with a short helix at 75–85. The Rossmann domain has βA 107–113, αA 119–129, βB 133–139, αB 143–157, βC 161–167, βD 186–191, αC 194–207 and βE 211–216.
- **Topology assumed:** the barrel is antiparallel hairpins in order 1‑2‑3‑4‑5, closed by β6 pairing with both β5 and β1. The Rossmann sheet is parallel in the order B‑A‑C‑D‑E, with helices packed on both faces. The FAD motif sits next to the C‑terminal W218/F220.
- **Confidence:** these scores are heuristic ranks, not probabilities. I'm most confident in the β1–β2 and β4–β5 hairpins and the βA/βB/βC parallel pairs. I'm least confident in the helix–strand packing, the pairs between the two domains and the barrel‑closure pairs.
- **Main alternative:** a Greek‑key barrel, with β1 pairing β4 or β5 instead of the plain meander. That would move the barrel's long‑range pairs; the Rossmann domain would be unaffected.
