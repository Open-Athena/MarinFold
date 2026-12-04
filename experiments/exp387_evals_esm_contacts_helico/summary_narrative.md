## ESM contact heads through Helico

305 natural FoldBench monomers, exactly matching the blog's Figure 5.
Compare ESM-2 650M's released contact head with a new native-ConFind head.
Both conditions provide exactly floor(L/2) contacts to the same Helico model.

## Independent audit: the contact definition explains the gap

Released ESM-2 precision at L/2: 47.5% on native ConFind, 78.3% on 8 Å Cβ.
Same 305 proteins and fixed predictions; sequence separation at least six.
Long-range (separation >=24) Cβ precision: 67.4%; ConFind precision: 39.5%.
66% of the selected ConFind-negative pairs are valid Cβ contacts.
The refit scores 47.5% on ConFind and 69.5% on Cβ; it does not improve ranking.

## New ESM-C native-ConFind head improves contact precision

Frozen ESM-C 600M; 648 attention features and 649 trainable head parameters.
Same 256/64 independent PDB training/validation proteins and sampled labels as ESM2.
Validation BCE selects step 1500 before any FoldBench prediction.

Native-ConFind precision at L/2 on the exact 305-protein Figure 3 benchmark:
ESM-C 50.66% [48.89%, 52.46%]; ESM2 refit 47.46%; MarinFold 71.66%.
Paired ESM-C minus ESM2 gain: +3.20 percentage points [2.34, 4.05].
Neff <10 (14 proteins): ESM-C 25.18%, ESM2 25.94%; no gain in this subset.

Training loop: 2.15 seconds. Training feature extraction: 13.73 GPU-seconds.
All 305 predictions independently rescored; original baseline statistics match.
This extension evaluates contacts; ESM-C-conditioned Helico folding is untested.

## Independent audit: implementation and labels verified

Official ESM API rerun on all 305 proteins reproduces every archived precision.
Fresh released head weights match exactly; maximum score difference 8.64e-7.
All 305 original ConFind maps reproduce under the archived residue mapping.
Deposited numbering fixes 22 misaligned residues in 14 proteins; the effect on
released precision is only -0.0039 percentage points. The blog is unchanged.
All 1,310,720 training/validation labels checked; replayed head weights identical.

## Ground-truth contact density differs substantially

Same 305 proteins and common eligible residues across all three definitions.
Separation >=6: native ConFind 85,150 contacts; idealized Cβ 188,940;
observed Cβ 187,442. Idealized Cβ has 2.22 times as many contacts.
Separation >=24: native ConFind 60,484; idealized Cβ 131,188 (2.17 times).

68,167 contacts satisfy both ConFind and idealized Cβ at separation >=6:
80.1% of ConFind contacts, but only 36.1% of Cβ contacts. The sets are not nested.
These are ground-truth totals, before applying any prediction budget.
The focused Figure 3 retains the original native ConFind labels and L/2 budget.

## Small, independently trained readout

Frozen ESM-2 backbone; 660 channel weights and one intercept fit.
256 PDB training structures, 64 independent validation structures.
Native-amino-acid ConFind degree strictly >0.001; separation at least six.
FoldBench entries, 40% sequence clusters and additional MMseqs homologs excluded.
Independent validation selects step 200; FoldBench does not select the head.

## Refitting does not clearly improve folding

Released ESM-2 head: GDT-TS 0.4888, lDDT 0.6356.
New ConFind head: GDT-TS 0.4924, lDDT 0.6344.
Archived MarinFold -> Helico: GDT-TS 0.4783, lDDT 0.6225.

Refitted minus released GDT-TS: +0.0037, 95% interval [-0.0109, +0.0186].
All 305 proteins and 1,830 structures completed. Exactly L/2 contacts per map;
same Helico checkpoint, six recycles, three samples, confidence selection.

## Contact ranking is essentially unchanged

Released precision at L/2: 0.4748. Refitted precision: 0.4744.
Paired change: -0.0005; 95% interval [-0.0056, +0.0046].
Independent validation BCE improves (0.0523 -> 0.0369), but average precision
does not (0.3357 -> 0.3252). Better probability loss did not improve ranking.

## Figure 3: a large contact-precision gap

The focused Figure 3 shows the native-ConFind-trained ESM-2 head alongside
the nine original baselines, all evaluated against the same native ConFind truth.
Refitted ESM-2 precision: 0.4746; 95% interval [0.4580, 0.4911].

Exact Figure 3 precision at L/2 on the same 305 natural proteins:
MarinFold 0.7166; Sequence KNN 0.5411; released ESM-2 0.4750; new head 0.4746.
MarinFold minus released ESM: +0.2416, paired 95% interval [0.2237, 0.2593].
Refit minus released: -0.0004, interval [-0.0056, +0.0046].

These contact-precision differences do not translate into a comparable Helico
structure-accuracy advantage. This comparison does not identify the cause.
Figure 3 uses original-sequence separation >=6; the extra Helico mapped-sequence
filter is removed. This changes aggregate ESM precision by less than 0.0003.

## Low-depth subset remains difficult

14 natural proteins with Neff <10, using the original Figure 5 membership.
Released / new / MarinFold GDT-TS: 0.2203 / 0.2465 / 0.2846.
Refitted minus released: +0.0261, 95% interval [-0.0560, +0.1131].
This small subset does not establish a refitting gain.

Both new lines are available in standalone Figure 5 comparisons.
The blog is unchanged. Inputs, all predictions, timings, and the trained head
are published under open-athena/MarinFold in the HF bucket.
