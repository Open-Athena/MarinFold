# Rationale (iteration 2, starting from auto1)

Kept auto1's backbone: fold recognition first, one topology, the architecture reminders, the script and the honesty rules.

**1. Replaced the contact definition.** auto1 still described the native-side-chain variant (one contact per residue, C-beta under 6.5 Å, glycine at 0.05, Ala/Ser/Thr −0.2, large residues first, a "no glycine" check). The new text describes ConFind position contacts: 2.6 per residue, median C-beta 7.6 Å, residue identity irrelevant except as evidence of burial. All identity penalties and checks are gone.

**2. Bands instead of single ladders.** auto1 pushed same-face neighbours (i, j±2) to ladder −0.45 and gave each helix position one or two partners. Precision fell from 0.45 to 0.22 down the list because the model ran out of trusted pairs and moved to speculative pairings. Scores are now pairing confidence × place in band, so the full band of a trusted pairing comes before the centre of a speculative one. The geometry of what counts is my inference from the brief's statistics, not measured.

**3. Memory graded per pairing.** Runs that named a family (FimH-like, DarT, BEN) but reconstructed its topology scored 0.06–0.26 while scoring those pairings 0.80–0.90. Pairings are now labelled remembered, generic or inferred, and scored accordingly; sequence-neighbour and topology-independent pairings rank above distant inferred ones.

**4. Smaller changes.** A periodicity check for doubtful secondary structure (short-range precision was only 0.28); the scoring section and tail advice removed, as the brief requires; path names and IDs barred as evidence, after one session reported a PDB-like directory name.

Not changed: the warnings against 3D building and topology averaging.
