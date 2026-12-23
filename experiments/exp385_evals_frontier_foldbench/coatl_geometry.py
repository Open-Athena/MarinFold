"""Deterministic internal-coordinate decoding, independent of reference structures."""

import numpy as np

CHI_COUNTS = dict(zip("GASCVTPILDNHFYWEQMK R".replace(" ", ""),
                      [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4], strict=True))


def place_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray,
               length: float, angle: float, dihedral: float) -> np.ndarray:
    """Place D with a specified C-D length, B-C-D angle and A-B-C-D torsion."""
    direction = c - b
    direction /= np.linalg.norm(direction)
    normal = np.cross(b - a, direction)
    norm = np.linalg.norm(normal)
    if norm < 1e-10 or not 0 < angle < 180:
        raise ValueError("Degenerate predicted backbone geometry")
    normal /= norm
    theta, tau = np.deg2rad([angle, dihedral])
    return c + length * (-np.cos(theta) * direction + np.sin(theta) * (
        np.cos(tau) * np.cross(normal, direction) + np.sin(tau) * normal))


def decode_structure(text: str, sequence: str) -> dict[str, np.ndarray]:
    """Decode phi/psi/omega and Cprev-N-CA/N-CA-C/CA-C-Nnext angles.

    Backbone bond lengths are fixed at N-CA=1.458, CA-C=1.525, C-N=1.329 Å.
    Cβ is reconstructed using ProteinMPNN's pseudo-CB expression;
    glycine uses CA. Side-chain chi predictions are retained in raw output but
    do not affect these backbone/contact metrics. No relaxation or truth enters.
    """
    lines = text.strip().splitlines()
    if len(lines) != len(sequence):
        raise ValueError("Structure does not cover the full input sequence")
    rows = []
    for i, (line, aa) in enumerate(zip(lines, sequence, strict=True)):
        fields = line.split(",")
        # Unknown X has no defined side-chain torsions. The unconstrained-X arm
        # must still preserve its literal residue and backbone position.
        if fields[0] != aa or len(fields) != 7 + CHI_COUNTS.get(aa, 0):
            raise ValueError(f"Residue identity or field count differs at {i + 1}")
        values = [np.nan if x == "-" else float(x) for x in fields[1:]]
        missing = {j for j, v in enumerate(values) if np.isnan(v)}
        expected = ({0, 3} if i == 0 else set()) | ({1, 2, 5} if i == len(sequence) - 1 else set())
        if missing != expected or any(not np.isfinite(v) for j, v in enumerate(values) if j not in expected):
            raise ValueError(f"Unexpected missing/nonfinite angle at {i + 1}")
        if any(abs(v) > 180 for v in values if np.isfinite(v)):
            raise ValueError("Angle outside the published grammar")
        rows.append(values[:6])
    angles = np.asarray(rows)
    n, ca, c = (np.zeros((len(sequence), 3)) for _ in range(3))
    if not 0 < angles[0, 4] < 180:
        raise ValueError("Degenerate first backbone angle")
    ca[0] = [1.458, 0, 0]
    theta = np.deg2rad(angles[0, 4])
    c[0] = ca[0] + 1.525 * np.array([-np.cos(theta), np.sin(theta), 0])
    for i in range(1, len(sequence)):
        n[i] = place_atom(n[i-1], ca[i-1], c[i-1], 1.329, angles[i-1, 5], angles[i-1, 1])
        ca[i] = place_atom(ca[i-1], c[i-1], n[i], 1.458, angles[i, 3], angles[i-1, 2])
        c[i] = place_atom(c[i-1], n[i], ca[i], 1.525, angles[i, 4], angles[i, 0])
    b, d = ca - n, c - ca
    cb = ca - 0.58273431 * np.cross(b, d) + 0.56802827 * b - 0.54067466 * d
    cb[np.array(list(sequence)) == "G"] = ca[np.array(list(sequence)) == "G"]
    return {"n": n, "ca": ca, "c": c, "cb": cb, "angles": angles}
