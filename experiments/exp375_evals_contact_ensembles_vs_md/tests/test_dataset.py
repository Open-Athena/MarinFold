# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from exp375 import dataset as D
import pytest


def test_contacts_to_pairs_filters_symmetry_threshold():
    pos_to_seq = list(range(20))
    contacts = [
        (0, 6, 0.5),     # kept: sep exactly 6
        (7, 1, 0.2),     # kept, reversed order -> canonical (1,7)
        (1, 7, 0.3),     # duplicate of (1,7): max degree wins
        (0, 5, 0.9),     # dropped: sep 5
        (2, 15, 0.0009), # dropped: below 0.001
        (3, 12, 0.001),  # kept: threshold is >=
        (4, 4, 0.9),     # self
        (0, 19, 0.4),
    ]
    pairs, deg = D.contacts_to_pairs(contacts, pos_to_seq, length=19)  # 19 -> index 19 out of range
    assert pairs.tolist() == [[0, 6], [1, 7], [3, 12]]
    assert np.allclose(deg, [0.5, 0.3, 0.001])
    assert pairs.dtype == np.int32 and deg.dtype == np.float32
    assert (pairs[:, 0] < pairs[:, 1]).all()


def test_map_residues_gaps_and_mismatch():
    seq = "ACDEFGHIKL"
    # residue numbers 1..10 except 4 missing, residue 7 has wrong identity, one out-of-range
    res = [NS(resnum=n, resname=nm) for n, nm in
           [(1, "ALA"), (2, "CYS"), (3, "ASP"), (5, "PHE"), (6, "GLY"), (7, "TRP"), (8, "ILE"), (11, "LEU")]]
    p2s, resolved, mism = D.map_residues(res, seq)
    assert p2s == [0, 1, 2, 4, 5, -1, 7, -1]
    assert mism == 2
    assert resolved.tolist() == [1, 1, 1, 0, 1, 1, 0, 1, 0, 0]
    # unmapped residues never produce contacts
    pairs, _ = D.contacts_to_pairs([(0, 5, 1.0), (0, 6, 1.0)], p2s, len(seq))
    assert pairs.tolist() == [[0, 7]]


def test_splits_nested_and_seeded():
    rng = np.random.default_rng(0)
    n = 1500
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    L = rng.integers(30, 600, n)
    df = pd.DataFrame({
        "protein_id": [f"{i:04d}_A" for i in range(n)], "pdb_id": [f"{i:04d}" for i in range(n)],
        "chain": "A", "length": L, "sequence": ["".join(rng.choice(aas, l)) for l in L],
        "avg_RMSF": rng.random(n) * 3})
    plddt = {p: float(rng.random() * 100) for p in df.protein_id}
    a = D.select_splits(df, plddt=plddt)
    b = D.select_splits(df, plddt=plddt)
    assert a.protein_id.tolist() == b.protein_id.tolist()
    assert len(a) == 506 and a.in_benchmark.sum() == 1 and a.in_pilot.sum() == 10
    assert a.in_pilot30.sum() == 30 and a.in_intermediate.sum() == 50 and a.in_table80.sum() == 80
    for small, big in [("benchmark", "pilot"), ("pilot", "pilot30"), ("pilot30", "intermediate"),
                       ("intermediate", "table80"), ("table80", "full")]:
        assert (a["in_" + big] | ~a["in_" + small]).all(), (small, big)
    assert a[a.in_pilot].length.max() <= D.MAX_LEN_PILOT
    assert a[a.in_table80].length.max() <= D.MAX_LEN_TABLE
    assert a[a.in_table80].stratum.value_counts().eq(20).all()


def test_real_fixture_if_available():
    pid = "3c05_A"
    pdb = D.RAW / "entries" / pid / f"{pid}.pdb"
    ref = D.ROOT / "data" / "reference" / f"{pid}.npz"
    if not (pdb.exists() and ref.exists()):
        pytest.skip("real data not downloaded")
    z = np.load(ref)
    p = z["pairs"]
    assert (p[:, 0] < p[:, 1]).all() and ((p[:, 1] - p[:, 0]) >= 6).all()
    assert len(set(map(tuple, p.tolist()))) == len(p)
    assert (z["degree"] >= 0.001).all()
    assert len(z["resolved"]) == 62
