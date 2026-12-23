"""Test geometric contact boundaries and missing-atom handling."""

import gzip
from pathlib import Path

import numpy as np
import pytest

from analyze_variants import cb_truth
from prepare_geometry import geometric_truth


def test_cb8_boundary_and_unresolved_positions() -> None:
    coords = np.array([[0., 0., 0.], [8., 0., 0.], [8.001, 0., 0.], [np.nan, np.nan, np.nan]])
    truth, resolved = cb_truth(coords)
    assert resolved.tolist() == [0, 1, 2]
    assert truth[0, 1] and not truth[0, 2]
    assert not truth[3].any()


def test_reference_label_indices_glycine_and_missing_cb(tmp_path: Path) -> None:
    source = """data_example
_entity_poly.entity_id 1
_entity_poly.pdbx_seq_one_letter_code_can GAA
loop_
_atom_site.label_entity_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.label_atom_id
_atom_site.pdbx_PDB_model_num
_atom_site.occupancy
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.label_comp_id
1 A 1 CA 1 1.0 0 0 0 GLY
1 A 2 CA 1 1.0 4 0 0 ALA
1 A 3 CB 1 0.3 5 0 0 ALA
1 A 3 CB 1 0.7 8 0 0 ALA
1 A 3 CA 1 1.0 7 0 0 ALA
#
"""
    path = tmp_path / "example.cif.gz"
    with gzip.open(path, "wt") as stream:
        stream.write(source)
    ca, cb = geometric_truth(path, "GAA")
    np.testing.assert_equal(ca[:, 0], [0, 4, 7])
    np.testing.assert_equal(cb[:, 0], [0, np.nan, 8])
    with pytest.raises(ValueError, match="exact full entity sequence"):
        geometric_truth(path, "AGA")
