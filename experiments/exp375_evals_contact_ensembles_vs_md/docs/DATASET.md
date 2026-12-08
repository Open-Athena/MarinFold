# Dataset and reference contacts

Reproducible with `uv run python -m exp375.dataset {build,fetch,reference,md,af2} --split <name>`; tests in `tests/test_dataset.py`.

## 1. Provenance: what is recoverable and what is not

Searched: issue #375 (body + 3 comments), #376 (body + comment), the GitHub issue-search API for `ATLAS`, and the upstream repo (grep for ATLAS, 506, exp375, mdCATH, familiar/unfamiliar, foldseek).

* **No list of the 80, the 30, or the 506 proteins exists anywhere.** Nothing named exp375 is in the upstream repo.
* **80 proteins**: only issue #375, gideonite 2026-11-05: "Only tried this on a 80 out of ~1.9k subset of ATLAS" and UPDATES.md ("first MD comparison covers 80 ATLAS proteins"). 59/21 split is by "MarinFold's own confidence (samples agree / samples scatter)"; the threshold is not given.
* **30 proteins**: issue #375 body: "Pilot first: ~30 ATLAS proteins stratified rigid/flexible x easy/hard." The calibration caption "30 proteins" is from the figure (see docs/TARGETS_375.md). #376 reuses "this pilot" but gives no list (it only cites the AlphaFlow 1,265/39/82 split, and premval's 82 test chains; those lists are in other repos, not obtained here and not necessarily related to the 80).
* **506**: appears NOWHERE in the issue, the comments, the issue search, or the repo (the only "506" hits are unrelated token ids / coordinates). It comes only from the task brief for this local run. The brief's "506-protein ATLAS screen with one experimental structure per protein" has no recoverable source.
* **"Known-fold / unfamiliar-fold"**: no such term in #375/#376. The nearest upstream notion is exp41 (`experiments/exp41_evals_foldseek_train_similarity`): foldseek TM-score of a query against MarinFold training-set cluster representatives (`afdb-24M` `struct_cluster_id`); "same-fold boundary" is a TM threshold. No ATLAS labels exist. `fold_familiarity` is therefore **null for every protein**. To fill it: run `query_similarity.py` from exp41 on the ATLAS start structures against the training reps DB (needs the foldseek DB download; not done here) and threshold TM (exp41's boundary).
* The issue's #375 ground truth is **ATLAS MD contact frequencies** (plus the starting PDB structure as a static baseline); the task brief for this local run says "one experimental structure per protein". We build both: `data/reference/` (static, the ATLAS start structure) and `data/reference_md/` (MD). MD is primary, as in the issue.

## 2. ATLAS source

* Index: `https://www.dsimb.inserm.fr/ATLAS/api/parsable` -> `ATLAS_parsable_latest.zip` (sha256 c9cba2b7190676814bb83daf11fcfe92ad0c3a3cdaca4eb4782ca6b98c67b75e, server Last-Modified 2024-11-10, downloaded 2026-11-14). Contains `2023_03_09_ATLAS_info.tsv`: 1938 chains (the "~1.9k"), columns incl. PDB id_chain, length, UniProt, sequence, avg_RMSF, ECOD/CATH. License CC-BY-NC 4.0. See `data/raw/atlas/MANIFEST.json`.
* Per entry, REST API: `https://www.dsimb.inserm.fr/ATLAS/api/ATLAS/analysis/{pdb_chain}` (GET; ~65 MB zip, 3 replicate protein-only `*_R{1,2,3}.xtc` of 1000 frames each (100 ns, 100 ps/frame), `{id}.pdb` = the structure that launched MD, `{id}_corresp.tsv`, `{id}_pLDDT.tsv`, RMSF/Neq etc.). `.../ATLAS/protein/{id}` is a 615 MB full-trajectory zip (not used). The server honours HTTP Range, so small members are pulled without the whole zip (`RangeFile`). Per-entry URL/sha256/date in `data/raw/atlas/entries/{id}/fetch.json` and `analysis_zip.json`.
* ATLAS ships **no AF2 coordinates**, only AF2 pLDDT.

## 3. Splits (`data/proteins.parquet`) - ALL RECONSTRUCTIONS

Seed 375. Pool: ATLAS index, valid 20-letter sequence, 30<=L<=1024 (AlphaFlow cap, #376), one chain per PDB entry. `full` = random 506 of the pool (506 is the brief's number; contents invented). Nested: `benchmark`(1) < `pilot`(10) < `pilot30`(30) < `intermediate`(50) < `table80`(80) < `full`(506). Columns `in_<split>` give nested membership; `split` is the smallest tier. Extra columns: `stratum`, `mean_plddt_atlas`, `avg_RMSF`, `ecod_architecture`...

* table80 / pilot30 candidates: `full` members with L<=400 (reconstruction choice, keeps 600-frame pyconfind affordable). 2x2 strata: rigid/flexible = ATLAS `avg_RMSF` below/above candidate median; easy/hard = mean ATLAS-shipped AF2 pLDDT above/below median (our documented proxy for difficulty; the original "easy/hard" is undefined). table80 = 20 per stratum; pilot30 = 8,8,7,7 nested.
* pilot(10): length-stratified from pilot30 members with L<=250. benchmark: pilot member closest to L=70 (6fbz_B, 81 aa).
* Length distributions: `data/dataset/length_distribution.json` (also per split and per protein).

## 4. Reference contacts

* Definition verified in upstream: `contacts_v1/generate.py` keeps a contact iff `(seq_j - seq_i) >= 6` and `degree >= 0.001` (config defaults `min_seq_separation=6`, `min_contact_degree=0.001`; exp82 uses `d >= MIN_DEG and (j-i) >= MIN_SEP`). So **>=** for both, i.e. |i-j|>=6. Code path: `marinfold.document_structures.contacts_v1.parse.analyze_structure` (pyconfind, native_only=True, defaults), then our `contacts_to_pairs` applies the filters in *model-sequence index space* (upstream applies sep to pyconfind's compact position index, which differs when residues are missing).
* **Sequence** = ATLAS index `sequence` (the residues of the MD starting structure; ATLAS renumbers 1..L and rebuilt short gaps with MODELLER/AF2 and may include expression tags), NOT SEQRES. It equals the PDB residues for every protein (checked by `map_residues`: mismatches counted in each sidecar).
* **Numbering**: index = ATLAS residue number - 1. Author numbering is in `corresp.tsv` (not used). Chain: the ATLAS PDB has a single unnamed chain; `chain` in proteins.parquet is the PDB chain of the id.
* **resolved** = residue has coordinates in the ATLAS starting structure (normally all True). ATLAS *modeled* gap residues (corresp `gap=1`) are included as resolved because MD simulated them and MD ground truth covers them; counts are in each sidecar (`corresp_flag_counts`). Pairs touching an unmapped residue are excluded.
* Symmetry: only i<j stored; duplicates collapsed (max degree).
* Static references computed for all 506 proteins (CPU, ~0.1-3 s/protein excluding download; downloads dominate).
* **MD** (`data/reference_md`): the same pipeline on every frame; f_ij = fraction of frames with the contact. "600 frames per protein" -> reconstruction: 3 replicates x 200 frames (every 5th of the 1000 production frames, t=0 frame dropped). Which replicates/stride the original used is unknown. Only pairs with f>0 are stored.
* **AF2** (`data/reference_af2`): AFDB (current version, v6) model by UniProt accession; ATLAS sequence aligned to the UniProt sequence by difflib matching blocks (ATLAS `UnP_num` numbers the mature chain, not the UniProt entry, so it cannot be used). Not available for entries without an AFDB model (404) or whose model has no protein residues. AFDB v6 is newer than the AF2 v2.1 ATLAS mention; the original baseline source is unknown.

## 5. Discrepancies to keep in mind

| Item | Issue #375 | Task brief | Handled as |
|---|---|---|---|
| set size | 80 (Brier), 30 (calibration) of ~1.9k | 506 | table80/pilot30 primary; 506 `full` is a lower-priority reconstruction |
| ground truth | MD frame contact frequencies | one experimental structure | both built |
| familiarity | none (split is by model confidence) | known/unfamiliar fold | null; foldseek recipe above |
