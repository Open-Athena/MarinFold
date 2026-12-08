# Reproduction targets from issue #375 (comment by gideonite, 2026-11-05)

## Brier table (MD frames as outcomes; ATLAS, 600 frames/protein; 80 of ~1.9k ATLAS proteins)
| Proteins (split by MarinFold's own confidence) | n | MarinFold | AlphaFold2 | Experimental structure | Always guess the average |
|---|---|---|---|---|---|
| Most confident (samples agree) | 59 | 0.083 | 0.104 | 0.152 | 0.233 |
| Least confident (samples scatter) | 21 | 0.165 | 0.097 | 0.138 | 0.197 |
| All | 80 | 0.104 | 0.102 | 0.149 | 0.224 |

## Calibration figure (docs/original_issue375_calibration.png)
"Contacts grouped by how often they appear in 1,000 predictions; 30 proteins."
Temperatures 0.7, 1.0 (default), 1.3. x = MarinFold frequency, y = how often contact is real.
Point x-positions read off the figure (bin means, T=1): ~0.00, 0.01, 0.03, 0.07, 0.14, 0.25, 0.35, 0.45,
0.55, 0.65, 0.75, 0.85, 0.96 -> bins likely [0,.005),[.005,.02),[.02,.05),[.05,.1),[.1,.2), then 0.1-wide, [.9,1].
T=1 curve hugs the diagonal; T=1.3 lies above (underconfident); T=0.7 slightly below in the middle.

## Unknowns (must be reconstructed and documented, never invented silently)
- Exact protein lists (30 and 80), "own confidence" split definition and threshold, which ATLAS replicates/frames,
  AF2 model source, climatology aggregation (per protein vs pooled), Brier aggregation (per-protein mean vs pooled),
  whether all eligible pairs or only some were scored, bin edges.
