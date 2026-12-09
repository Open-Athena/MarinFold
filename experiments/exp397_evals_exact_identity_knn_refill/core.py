"""Exact exclusion decisions and the frozen sequence-KNN contact scorer."""

import numpy as np

FIELDS = "query target fident nident alnlen qlen tlen qcov tcov evalue bits qstart qend tstart tend qaln taln qseq tseq".split()
SCREEN_FIELDS = "query target alnlen qlen tlen qstart qend tstart tend evalue bits qaln taln".split()
INTEGER_FIELDS = "nident alnlen qlen tlen qstart qend tstart tend rank".split()
FLOAT_FIELDS = "fident qcov tcov evalue bits".split()


def numeric(row: dict) -> dict:
    """Parse exported alignment fields without trusting rounded identities."""
    return {k: int(v) if k in INTEGER_FIELDS else float(v) if k in FLOAT_FIELDS else v for k, v in row.items()}


def identity(row: dict) -> dict:
    """Count identical aligned columns and use integer threshold comparisons."""
    q, t = row["qaln"], row["taln"]
    length = int(row["alnlen"])
    assert len(q) == len(t) == length and length > 0
    assert all(a != "-" or b != "-" for a, b in zip(q, t, strict=True))
    matches = sum(a == b and a != "-" for a, b in zip(q, t, strict=True))
    qspan = int(row["qend"]) - int(row["qstart"]) + 1
    tspan = int(row["tend"]) - int(row["tstart"]) + 1
    assert qspan == len(q.replace("-", "")) and tspan == len(t.replace("-", ""))
    qlen, tlen = int(row["qlen"]), int(row["tlen"])
    broad = 2 * qspan >= qlen or 2 * tspan >= tlen
    high_identity = 10 * matches >= 3 * length
    return dict(matches=matches, exact_identity=matches / length, exact_qcov=qspan / qlen,
                exact_tcov=tspan / tlen, exact_rule=bool(high_identity and broad),
                high_identity=bool(high_identity), broad=bool(broad))


def transfer(row: dict, document: dict) -> set[tuple[int, int]]:
    """Map serialized training contacts only when both endpoints align."""
    assert row["tseq"] == document["sequence"]
    assert row["qaln"].replace("-", "") == row["qseq"][row["qstart"] - 1:row["qend"]]
    assert row["taln"].replace("-", "") == row["tseq"][row["tstart"] - 1:row["tend"]]
    qi, ti = row["qstart"] - 1, row["tstart"] - 1
    mapping = {}
    for a, b in zip(row["qaln"], row["taln"], strict=True):
        if a != "-" and b != "-":
            mapping[ti] = qi
        qi += a != "-"
        ti += b != "-"
    return {tuple(sorted((mapping[i], mapping[j]))) for i, j in document["contacts"]
            if i in mapping and j in mapping and abs(mapping[j] - mapping[i]) >= 6}


def matrix(hits: list[dict], documents: dict, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce exp94/325 integer voting, bitscore ties and float16 storage."""
    counts = np.zeros((length, length), dtype=np.float32)
    weights = np.zeros_like(counts)
    for hit in hits:
        for i, j in transfer(hit, documents[hit["target"]]):
            counts[i, j] += 1
            counts[j, i] += 1
            weights[i, j] += hit["bits"]
            weights[j, i] += hit["bits"]
    upper = weights[np.triu_indices(length, k=1)]
    low, high = float(upper.min()), float(upper.max())
    score = (counts + (weights - low) / (high - low + 1e-9) * 0.5).astype(np.float16)
    return score, counts


def rank(score: np.ndarray, truth: dict, separation: int) -> list[tuple[int, int]]:
    """Preserve resolved-position candidate order and stable zero-score ties."""
    resolved = np.array(sorted(truth["resolved"]), dtype=int)
    a, b = np.triu_indices(len(resolved), k=1)
    i, j = resolved[a], resolved[b]
    keep = j - i >= separation
    i, j = i[keep], j[keep]
    order = np.argsort(-score[i, j].astype(np.float64), kind="mergesort")[:truth["L"]]
    return list(zip(i[order].tolist(), j[order].tolist(), strict=True))


def truth_pairs(truth: dict) -> set[tuple[int, int]]:
    """Read the frozen contact definition without redefining contacts."""
    resolved = set(truth["resolved"])
    return {(int(i), int(j)) for i, j, degree in truth["contacts"]
            if degree >= .001 and j - i >= 6 and i in resolved and j in resolved}
