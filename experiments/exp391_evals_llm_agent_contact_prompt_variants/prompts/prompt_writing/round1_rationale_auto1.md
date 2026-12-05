# Rationale for recipe_auto1.txt

Built on recipe_v3_sc.txt, the best so far. Untested: I could not run sessions here.

## What changed and why

1. **Fold identification is the main step.** Wrong topology causes about half the top-pick errors, and nearest-neighbour transfer scores 0.657, so most targets have known relatives. The model must name the family from motifs, length and repeats, recall its architecture, and anchor it on this sequence. Two independent pieces of evidence are required before relying on a family. A short list of common strand orders is included.
2. **Scores track evidence, not element type.** sc ranked hairpins first at 0.95, yet the 6–11 band was no more precise than long-range. Ladders from a recalled architecture now score as high as hairpins, and remembered disulfides, metal ligands and catalytic pairs go first. This should lift long-range and R-precision, where most true contacts sit.
3. **Register parity is spelled out.** A ladder shifted by one is entirely wrong under the side-chain definition. Straight-across pairs on both sheet faces count, polar ones included (33% of truth).
4. **Concrete helix geometry.** Helix–helix and helix–sheet pairs get constant-sum / constant-difference rules like ladders.
5. **Effort is redirected.** The PNG is dropped, numbering is done in Python, and the model is told that 3D models and topology consensus hurt. A read-through of the top L/5 is added.
6. **No new reasoning stages.** Additions are knowledge and ranking guidance.

## Risks

- Misrecognition could put a wrong fold at high scores.
- The architecture list is from my memory and unverified; the thioredoxin line is the least certain.
- I read the rules as allowing a self-comparison of the sequence for repeats. Delete that clause if "no alignment tools" covers it.
- The prompt is about 50 lines longer than sc. If sc_min wins, trim the architecture list first.
