## ESM contact heads through Helico

305 natural FoldBench monomers, exactly matching the blog's Figure 5.
Compare ESM-2 650M's released contact head with a new native-ConFind head.
Both conditions provide exactly floor(L/2) contacts to the same Helico model.

## Small, independently trained readout

Frozen ESM-2 backbone; 660 channel weights and one intercept fit.
256 PDB training structures, 64 independent validation structures.
Native-amino-acid ConFind degree strictly >0.001; separation at least six.
FoldBench entries, 40% sequence clusters and additional MMseqs homologs excluded.
Independent validation selects step 200; FoldBench does not select the head.

## Contact prediction is complete

Released precision at L/2: 0.4748. Refitted precision: 0.4744.
Paired change: -0.0005; 95% interval [-0.0056, +0.0046].
No detectable contact-precision gain from this small linear refit.
Helico structure evaluation is in progress.
