I wrote the ranked list of 291 contacts and the script that generated it.

- `protein_21209f/protein_21209f_contacts.txt`
- `protein_21209f/protein_21209f_script.py`

**Recognition:** I think this belongs to the YqeY / GatB-tail (GatB_Yqey) family. The C-terminal "GMQDMGKV…" / "GRADMGKV…" repeat looks like the GatB tail. I'm only moderately sure, and I don't remember the 3D arrangement in detail. So little of the prediction comes from memory of the fold; almost all of it comes from heptad and burial patterns in the sequence, plus a generic model of helices packing in a bundle. The scores are heuristic ranks, not probabilities.

**Helices:** H1 7–29, H2 31–46, a loop at 47–54, H3 55–76, H4 79–96, H5 101–116, H6 120–132 and H7 137–152.

**Topology assumed:** each helix packs antiparallel against the next one. H1–H4 form an up-down four-helix bundle, with H1 also packing against H4. H5–H7 form a C-terminal subdomain whose glycine-rich helices H6 and H7 pack tightly. H5 bridges the two parts, packing against H4 and H6.

**Confidence:**
- **Most:** the hairpin core pairs 27–34, 21–39, 59–95, 62–92, 70–84, 121–147, 124–144 and 127–141.
- **Least:** contacts between helices that aren't next to each other (H2–H5, H3–H7, H5–H7) and the filler pairs at the bottom of the list.

**Main alternative:** H5–H7 might pack across the face of the N-terminal bundle rather than forming their own subdomain. That would add long-range H1/H3 contacts with H6/H7, and change the hairpin offsets, so many pairs would be shifted by one helical turn.
