# Rationale (iteration 3)

auto1 and loop2 score the same (0.383 vs 0.382), so I kept auto1's fold-recognition-first procedure but took loop2's contact definition and band model: auto1's definition (native side chains, glycine penalty, one contact per residue, "how the list is scored") is wrong for ConFind and disallowed by the brief, and correcting it cost nothing.

Changes, each tied to a diagnostic:

1. **Helix interfaces rank below ladders again.** loop2 scored helix stripe pairs level with ladder pairs and widened helix bands; top-L/5 precision fell on the helix-rich remembered folds (protein 6: 0.68/0.73 → 0.39/0.54; proteins 7 and 8 also down). Same-height stripe pairs are now ×0.8 and one-turn-off pairs ×0.65.
2. **Pattern-called β-hairpins are no longer top by rule.** Short-range precision is 0.28, and in β-rich proteins 2, 3 and 9 the all-range top was worse than the long-range top. Hairpins are now "established" (three criteria, 0.70) or "tentative" (0.55/0.45), with a note that sandwich strands often cross sheets.
3. **Registers get an explicit procedure.** Protein 10 ran twice with identical elements and strand order and scored 0.64 vs 0.29 at L/5. Added rules for hairpin, long-connection, parallel and helix registers, and a −0.10 penalty when undecided. Removed loop2's claim that register matters little.
4. **Recognition aids.** By-eye alignment to a recalled family member, a fit check of the remembered architecture against the sequence pattern, and matching the element-order string to known architectures when no family is found.

Not tested: all four are inferences from summary statistics, since I could not see the predictions themselves.
