model, and wrote [protein_21209f_script.py](protein_21209f/protein_21209f_script.py). I have launched the script to generate the ranked contact predictions and will wait for it to finish.
I refined the initial helical phase alignment and N'-staple geometry for `H5` in [protein_21209f_script.py](protein_21209f/protein_21209f_script.py) and re-launched the script; waiting for it to finish.
- [protein_21209f_contacts.txt](protein_21209f/protein_21209f_contacts.txt)
- [protein_21209f_script.py](protein_21209f/protein_21209f_script.py)

**Summary**
- **Recognition:** I did not recognise a specific protein (low certainty on exact identity), but recognised an all-alpha HEAT/ARM-like helical-repeat fold (~80% confidence) from homologous ~45-residue repeats (`30–77`, `77–120`) and tandem 17-residue `DMGKVxGxV` C-terminal repeats (`120–136`, `137–153`). Roughly 20% of the prediction reflects general memory of two-layer solenoid packing and 80% comes from sequence periodicity, helix-capping motifs, and electrostatics. Reported scores are heuristic ranks, not calibrated probabilities.
- **Secondary structure:** No beta-strands; unstructured N-tail (`1–5`); kinked/segmented alpha-helices `H1a` (`6–14`), `H1b` (`18–29`), `H2a` (`31–41`), `H2b` (`44–50`), `H3a` (`52–67`), `H3b` (`68–76`), `H4a` (`78–86`), `H4b` (`89–96`), `H5` (`101–116`, `L100` N'-staple), `H6` (`121–135`), and `H7` (`138–153`), punctuated by Gly/Pro/acidic caps.
- **Topology:** Curved right-handed two-layer solenoid with parallel inner up-helices (`H1`–`H3`–`H5`–`H7`) interleaved antiparallel with parallel outer down-helices (`H2`–`H4`–`H6`).
- **Confidence:** Most confident in antiparallel hairpin and repeat-core hydrophobic pairs (`L13–I48`, `L131–V144`, `I55–M96`, `L59–L92`, `F95–V105`); least confident in distal inter-repeat, small-residue, and surface salt-bridge pairs.
- **Alternative topology:** Folding `H6–H7` back onto `H1–H3–H5` via the `117–120` `GAAG` hinge (or inverted solenoid hand), shifting `H4/H5–H6/H7` contacts to `H1/H3–H6/H7` while preserving local hairpin contacts.

