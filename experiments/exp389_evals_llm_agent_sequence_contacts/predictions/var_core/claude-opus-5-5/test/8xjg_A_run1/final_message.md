I wrote both files:

- `protein_21209f/protein_21209f_contacts.txt` (291 lines, `i j score`)
- `protein_21209f/protein_21209f_script.py`

**Summary**

- **Recognition:** I think this is a YqeY-like protein, with a GatB/YqeY domain (similar to the C-terminal tail of GatB). That identification is fairly uncertain (about 60%). I only remember the fold in general terms: an all-α helical bundle. The script uses no specific residue-level memory. Pairs come from helix boundaries, hydrophobic periodicity and assumed helix packing.
- **Secondary structure (predicted):** H1 7–29, H2 31–50, H3 53–76, H4 79–96, H5 101–116, H6 120–132, H7 137–152. The Gly/Met-rich C-terminal region (117–153) is less certain.
- **Topology assumed:** Consecutive helices H1–H5 pack antiparallel as an up-down bundle. I added cross pairs H1–H3 and H2–H4 (parallel), H1–H4 and H3–H5. H6 and H7 form a small antiparallel hairpin that packs onto H5, and weakly onto H4. For each helix pair, the script chose the register that maximised hydrophobic pairing.
- **Confidence:** The highest-ranked pairs are core Leu/Ile/Val/Phe/Met pairs between adjacent helices, such as 9–48, 56–95, 59–92, 95–109 and 21–36. The C-terminal H6/H7 contacts and the salt bridges are the least reliable. The last part of the list is low-confidence filler. All scores are heuristic ranks, not probabilities.
- **Main alternative:** The C-terminal segment may be disordered or form a separate subdomain, and H1 may pack against H4 and H5 rather than H3. Either would shift the long-range pairs and remove the H5–H6/H7 contacts.
