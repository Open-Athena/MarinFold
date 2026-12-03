"""Check decoder chirality/indexing against independent geometric measurements."""

import numpy as np
import pytest
from Bio.PDB.vectors import Vector, calc_angle, calc_dihedral

from coatl_geometry import decode_structure


def angle(*coords: np.ndarray) -> float:
    """Measure an angle or dihedral independently through Biopython."""
    fn = calc_angle if len(coords) == 3 else calc_dihedral
    return float(np.rad2deg(fn(*(Vector(x) for x in coords))))


def test_backbone_torsions_and_bond_angles_round_trip() -> None:
    text = "A,-,-40,170,-,110,120\nG,-70,30,-170,120,110,120\nA,50,-,-,120,110,-"
    result = decode_structure(text, "AGA")
    n, ca, c = (result[k] for k in ("n", "ca", "c"))
    assert np.allclose(np.linalg.norm(n-ca, axis=1), 1.458)
    assert np.allclose(np.linalg.norm(c-ca, axis=1), 1.525)
    assert np.allclose(np.linalg.norm(c[:-1]-n[1:], axis=1), 1.329)
    assert angle(n[0], ca[0], c[0], n[1]) == pytest.approx(-40)
    assert angle(ca[0], c[0], n[1], ca[1]) == pytest.approx(170)
    assert angle(c[0], n[1], ca[1], c[1]) == pytest.approx(-70)
    assert angle(ca[1], c[1], n[2], ca[2]) == pytest.approx(-170)
    assert angle(c[1], n[2], ca[2], c[2]) == pytest.approx(50)
    assert angle(c[0], n[1], ca[1]) == pytest.approx(120)
    assert angle(n[1], ca[1], c[1]) == pytest.approx(110)
    assert angle(ca[1], c[1], n[2]) == pytest.approx(120)
    assert np.array_equal(result["cb"][1], ca[1])
    # ProteinMPNN's L-amino-acid pseudo-CB lies on this side of the N-CA-C plane.
    assert np.dot(np.cross(n[0]-ca[0], c[0]-ca[0]), result["cb"][0]-ca[0]) > 0


@pytest.mark.parametrize("text,sequence", [
    ("A,-,-40,180,-,110,120", "AA"),
    ("G,-,-,-,-,110,-", "A"),
    ("A,-,-,-,-,0,-", "A"),
    ("A,-,-,-,-,110,-,30", "A"),
    ("A,-,-40,180,-,110,120\nA,inf,-,-,120,110,-", "AA"),
])
def test_malformed_or_degenerate_output_is_not_repaired(text: str, sequence: str) -> None:
    with pytest.raises(ValueError):
        decode_structure(text, sequence)
