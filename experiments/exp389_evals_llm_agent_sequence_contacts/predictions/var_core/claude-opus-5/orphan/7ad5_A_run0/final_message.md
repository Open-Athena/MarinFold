Both files are written and validated: 230 unique lines, all `j − i ≥ 6`, ranked by score.

**Files**
- `protein_578de4/protein_578de4_contacts.txt`
- `protein_578de4/protein_578de4_script.py`

**Summary**

I did **not** recognise this as a specific protein or family. I considered cystatin, lipocalin/avidin, cupredoxin and β-trefoil folds and rejected each; a self-comparison found no significant internal repeat (best offset scored ~0). The prediction is essentially all sequence-derived, with only generic fold knowledge used.

Secondary structure (β-moment at 160°, turn propensity): β1 4–9, β2 11–16, β3 23–29, charged surface helix 30–40, β4 44–52, β5 55–61, β6 72–84 (bulge ~77/78), β7 89–96, β8 108–113, β9 117–121; long loops 62–71 and 97–107.

Topology assumed: all-antiparallel up-down meander barrel/sandwich, β1→β9 in order, β9/β1 closing parallel (odd strand count), helix capping the β3/β4 end. Registers were set for hydrophobic-face complementarity.

Most confident: the β4/β5 hairpin (G53-N54 turn), β7/β8 (V95-W108, L93-L110, V91-I112), β8/β9 (NPN turn), β2/β3. Least confident: the β9–β1 closure, the C3–C119/Cys-cluster guesses, helix and loop contacts, and all cross-core packing pairs.

Main alternative: a Greek-key/jellyroll sandwich instead of a meander. Hairpin ladders would survive, but strand neighbours — hence most long-range pairs, over half the list — would be reshuffled.
