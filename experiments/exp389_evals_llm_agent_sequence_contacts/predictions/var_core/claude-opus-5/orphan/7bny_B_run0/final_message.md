Files written:

- `protein_36765b/protein_36765b_contacts.txt` (266 ranked pairs)
- `protein_36765b/protein_36765b_script.py`

**Summary**

I did not recognise this as a specific protein. I assigned it to the **β-trefoil superfold** (IL-1/FGF/ricin-B/Kunitz-STI class) with roughly 35–40% confidence, from sequence features only: length 140, no helical periodicity anywhere, three Trp spaced *exactly* 36 apart (W35/W71/W107), the best ungapped self-similarity at offsets 36 and 72, and Gly-centred tight turns at G23, G32, G57, G127. The fold's generic geometry (not any remembered sequence) supplied the topology; registers came from the turn positions and the burial profile I computed.

Strands (b1–b4 per subdomain): 12–19, 24–30, 34–40, 41–47 | 51–57, 62–68, 73–80, 85–92 | 102–109, 114–121, 127–134, 134–140. Loops: 20–23, 31–33, 58–61, 69–72, 81–84, 93–101, 110–113, 122–126.

Topology: all-antiparallel; six-stranded barrel b1(1)-b4(1)-b1(2)-b4(2)-b1(3)-b4(3); triangular cap from the three b2–b3 hairpins.

Most confident: the cap hairpins 24–30/34–40 (F29:W35, R27:E37, E25:H39) and 114–121/127–134 (F121:Y128, L117:L132, F115:I134); then 12–19/24–30. Least confident: the 93–101 loop, the N-terminal arm 1–11, the cap-triangle ladders, and the barrel closure 134–140/12–19.

Main alternative: two tandem ~70-residue β-sandwich domains (offset-72 self-score was also high). That would keep the hairpins but replace every inter-subdomain barrel pair with intra-domain sheet packing within 1–70 and 71–140.
