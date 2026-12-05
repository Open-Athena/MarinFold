I wrote the ranked list of 291 pairs, and the script that makes it reproduces the file.

Files:
- `protein_21209f/protein_21209f_contacts.txt`
- `protein_21209f/protein_21209f_script.py`

**Recognition:** I think this is a GatB/YqeY-family protein: an all-helical domain like the C-terminal tail of GatB, followed by two short "DMGKV…" repeats. I'm moderately sure of the family but don't remember the 3D arrangement. So only "all-helical, with helices packed as hairpins" comes from memory; every specific pair comes from the sequence pattern.

**Predicted helices:** H1 7–29, H2 31–48, H3 54–76, H4 78–96, H5 100–116, H6 121–132, H7 139–152. Gly and Pro residues at 30, 49–53, 77, 97–99 and 117–120 mark the breaks between them.

**Assumed topology:** each helix packs antiparallel against the next one, in a chain of up-down hairpins. I picked the pairing registers from the spacing of hydrophobic positions. Helices two apart (H1/H3, H2/H4, H3/H5) pack against each other in parallel, which gives bundles of three to four helices. The two repeats (H6, H7) pack against each other and against H5.

**Confidence:** the ranks are heuristic, not probabilities. The pairs I trust most are at the hairpins: 27–36, 19–44, 48–55, 44–59, 59–95, 62–92, 73–81 and 89–108. I trust least the long-range pairs: H1–H4, H1–H5 and anything involving H6/H7.

**Main alternative:** H4 and H5 could pack against H1 instead of continuing the bundle from H3. That would change most of the contacts between residues more than about 50 apart, while the hairpin contacts would stay the same.
