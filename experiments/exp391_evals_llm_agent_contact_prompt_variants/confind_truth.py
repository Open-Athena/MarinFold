"""Build the ConFind ground truths in data/ (gt_universe format: stem, L, resolved, contacts [i, j, degree], 0-based).

Same pipeline as experiments/exp74 pyconfind_contacts.py / exp245 (RCSB -assembly1 mmCIF): the first model, the one chain, ligands and waters
removed, assembly=None, contact_distance 3.0, dcut 25, clash_distance 2.0, structure residues mapped onto the input
sequence with difflib. Two modes:

  native  native_only=True  - MarinFold's setting: only the residue actually present is placed, so a glycine never
                              has a contact and the truth holds ~0.9 contacts a residue.
  full    native_only=False - ConFind's default: all 18 substitutable amino acids and their rotamers are placed at
                              every position, so contact degree belongs to the backbone position (~2.6 a residue).
                              On pyconfind's own golden files (1CRN, 1EJG, 1UBQ) this mode is byte-identical to the
                              ConFind C++ binary.

Test proteins use the input sequence in data/targets.csv (exp245's). Orphans are not in exp245: their input sequence
IS the observed chain (every residue resolved), so the mapping is the identity.

  uv run python confind_truth.py --mode=full    -> data/truth_confind_full.jsonl
  uv run python confind_truth.py --mode=native --type=orphan -> data/truth_confind_native_orphans.jsonl
"""
import argparse
import csv
import difflib
import gzip
import json
import os
import urllib.request
from multiprocessing import Pool

import gemmi
import pyconfind

D = os.path.dirname(os.path.abspath(__file__))
THREE = dict(ALA='A', ARG='R', ASN='N', ASP='D', CYS='C', GLN='Q', GLU='E', GLY='G', HIS='H', ILE='I', LEU='L', LYS='K',
             MET='M', PHE='F', PRO='P', SER='S', THR='T', TRP='W', TYR='Y', VAL='V')
CANON = {'MSE': 'MET', 'HSD': 'HIS', 'HSE': 'HIS', 'HSP': 'HIS'}


def align(obs: str, ref: str) -> list:
    """exp74's align_obs_to_ref: structure position -> input-sequence position (None where unmatched)."""
    if obs == ref:
        return list(range(len(obs)))
    m = [None] * len(obs)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=obs, b=ref, autojunk=False).get_opcodes():
        if tag in ('equal', 'replace'):
            for k in range(min(i2 - i1, j2 - j1)):
                m[i1 + k] = j1 + k
    return m


def structure(pdb_id: str, chain: str, cache: str) -> gemmi.Structure:
    # (exp245 builds its truth from RCSB's -assembly1 mmCIF, so this does too; when assembly 1 does not contain the
    #  chain - 7BNY's chain B is not in it - the asymmetric unit is used instead)
    path = os.path.join(cache, '%s-assembly1.cif' % pdb_id.lower())
    if not os.path.exists(path):
        urllib.request.urlretrieve('https://files.rcsb.org/download/%s-assembly1.cif' % pdb_id.lower(), path)
    if chain not in [c.name for c in gemmi.read_structure(path)[0]]:
        path = os.path.join(cache, '%s.cif.gz' % pdb_id.lower())
        if not os.path.exists(path):
            urllib.request.urlretrieve('https://files.rcsb.org/download/%s.cif.gz' % pdb_id.upper(), path)
    st = gemmi.read_structure(path)
    st.setup_entities()
    while len(st) > 1:
        del st[1]
    for name in [c.name for c in st[0]]:
        if name != chain:
            st[0].remove_chain(name)
    st.remove_ligands_and_waters()
    st.remove_empty_chains()
    return st


def job(args: tuple) -> dict:
    row, native, cache = args
    st = structure(row['pdb_id'], row['chain'], cache)
    a = pyconfind.analyze(st, native_only=native, contact_distance=3.0, dcut=25.0, clash_distance=2.0, assembly=None)
    obs = ''.join(THREE.get(CANON.get(n, n), 'X') for n in a.positions_dataframe()['resname'])
    mp = align(obs, row['sequence'])
    contacts = []
    for c in a.report.contacts:
        ci = mp[c.pos_i] if c.pos_i < len(mp) else None
        cj = mp[c.pos_j] if c.pos_j < len(mp) else None
        if ci is None or cj is None or ci == cj:
            continue
        contacts.append((min(ci, cj), max(ci, cj), float(c.degree)))
    return {'stem': row['target'], 'L': len(row['sequence']), 'resolved': sorted({c for c in mp if c is not None}),
            'contacts': sorted(contacts), 'mode': 'native_only' if native else 'full'}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('native', 'full'), required=True)
    p.add_argument('--type', choices=('test', 'orphan', 'all'), default='all')
    p.add_argument('--out', default=None)
    p.add_argument('--procs', type=int, default=8)
    a = p.parse_args()
    rows = [r for r in csv.DictReader(open(os.path.join(D, 'data', 'targets.csv'))) if a.type in ('all', r['type'])]
    cache = os.path.join(D, '.cif_cache')
    os.makedirs(cache, exist_ok=True)
    out = a.out or os.path.join(D, 'data', 'truth_confind_%s.jsonl' % a.mode)
    with Pool(a.procs) as pool, open(out, 'w') as f:
        for rec in pool.imap(job, [(r, a.mode == 'native', cache) for r in rows]):
            f.write(json.dumps(rec) + '\n')
            print(rec['stem'], len(rec['contacts']), flush=True)


if __name__ == '__main__':
    main()
