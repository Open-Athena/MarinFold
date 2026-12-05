Files:
- `protein_21209f/protein_21209f_contacts.txt` (291 lines, verified i<j, j−i≥6, unique)
- `protein_21209f/protein_21209f_script.py`

**Recognition.** The motif `AMKAKDKLRLGTIRLALAAIKQRE` reads to me as the YqeY / GatB C-terminal domain family (PF09424-like) — moderate confidence, from memory, not looked up. Memory contributed only the expectation "~150 aa, all-α, up-down bundle"; every register, buried face and interface comes from periodicity computed on this sequence.

**Secondary structure** (breakers P6, G30/T31, N51-D54, G77, P97-P99, G117-G120, P133-G137): H1 6–29, H2 32–50, H3 55–76, H4 80–96, H5 100–116, H6 121–132, H7 138–152. No strands.

**Topology assumed.** Up-down α-bundle, odd helices "up", even "down"; all six consecutive pairs antiparallel hairpins. I built two explicit 3D layouts and averaged their scores: (A) closed ring H1-H2-H3-H4-H5-H1; (B) square bundle H1–H4 with H5 in the H4/H1 groove. In both, the short Gly-rich C-terminal hairpin H6-H7 packs outside against H1/H5; its internal register is independently supported by a 17-residue repeat and GxxxG faces (G125/G129 vs G142/G146), giving i+j ≈ 271. All loops span their modelled gaps.

**Most confident:** consecutive-helix cores — H2/H3 (36-73, 32-73, 39-66), H3/H4 (56-96, 63-89, 63-92), H6/H7 (124-148, 124-144). **Least confident:** everything touching H6/H7 against the core (H1-H6, H1-H7), and the H1-H5/H1-H4 closure, which is exactly where models A and B disagree.

**Main alternative:** H5 not closing the ring against H1 but packing against H2/H3, with H6-H7 capping the opposite bundle end — that would delete the ~25 H1-H5 and ~20 H1-H6/H1-H7 pairs and replace them with H2-H5/H3-H5 and H3-H6/H4-H6 contacts.
