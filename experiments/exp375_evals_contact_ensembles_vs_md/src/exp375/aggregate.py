# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Raw sampled contact maps -> p_ij over the full eligible universe.

Pair indexing: the universe of eligible pairs for a protein of length L is
``np.triu_indices(L, k=MIN_SEP)`` filtered to resolved residues. Pair code = i*L + j; the
universe codes are strictly increasing (row-major), so membership/index lookup is a searchsorted.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import MIN_SEP, sha256_file


# ----------------------------------------------------------------------------- universe
def eligible_pairs(L: int, resolved: np.ndarray | None = None, min_sep: int = MIN_SEP):
    """(i, j) int32 arrays of all eligible pairs, i<j, j-i>=min_sep, both residues resolved."""
    i, j = np.triu_indices(L, k=min_sep)
    if resolved is not None:
        resolved = np.asarray(resolved, bool)
        if len(resolved) != L:
            raise ValueError(f"resolved has length {len(resolved)} != L={L}")
        keep = resolved[i] & resolved[j]
        i, j = i[keep], j[keep]
    return i.astype(np.int32), j.astype(np.int32)


def pair_codes(i, j, L):
    return np.asarray(i, np.int64) * L + np.asarray(j, np.int64)


def canonical_pairs(pairs: np.ndarray):
    """Swap so i<j, drop i==j, drop duplicates. Returns int64 [K,2] sorted."""
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    a = np.minimum(pairs[:, 0], pairs[:, 1]); b = np.maximum(pairs[:, 0], pairs[:, 1])
    keep = a != b
    out = np.unique(np.stack([a[keep], b[keep]], 1), axis=0)
    return out


def labels_from_reference(ref_pairs: np.ndarray, iu, ju, L):
    """y over the universe (uint8) and number of reference contacts outside the universe."""
    rp = canonical_pairs(ref_pairs)
    u = pair_codes(iu, ju, L)
    rc = pair_codes(rp[:, 0], rp[:, 1], L) if len(rp) else np.zeros(0, np.int64)
    y = np.isin(u, rc).astype(np.uint8)
    return y, int(len(rc) - y.sum())


# ----------------------------------------------------------------------------- raw samples
@dataclass
class RawSamples:
    sample_index: np.ndarray   # [M] sorted ascending
    offsets: np.ndarray        # [M+1]
    contacts: np.ndarray       # [T,2] reordered to match sample_index order
    finished: np.ndarray       # [M] bool
    n_generated_tokens: np.ndarray
    flags: dict = field(default_factory=dict)  # incomplete batches, duplicates, gaps

    @property
    def n(self) -> int:
        return len(self.sample_index)


def load_raw(protein_dir, verify: bool = True) -> RawSamples | None:
    """Load all valid batches of a protein. A batch is valid only if its sidecar exists and the
    sidecar's ``sha256`` equals the sha256 of the npz (when verify). Invalid ones are skipped and
    listed in ``flags['incomplete_batches']``. Duplicate sample_index across batches: first wins.
    The runner changes ``config_hash`` when a sampling setting changes. Batches of an earlier
    setting can stay on disk, so the samples that are kept must all have one ``config_hash`` (when
    verify); if not, this function raises ValueError."""
    d = Path(protein_dir)
    flags = {"incomplete_batches": [], "duplicate_samples": 0, "gaps": False}
    seen, parts, hashes = set(), [], set()
    for f in sorted(d.glob("batch_*.npz")):
        side = f.with_suffix(".json")
        chash = None
        if verify:
            try:
                meta = json.loads(side.read_text()) if side.exists() else {}
                ok = "sha256" in meta and meta["sha256"] == sha256_file(f)
                chash = meta.get("config_hash")
            except Exception:  # an unreadable sidecar marks the batch incomplete; it is reported in flags
                ok = False
            if not ok:
                flags["incomplete_batches"].append(f.name); continue
        try:
            z = np.load(f)
            off, con, si = z["offsets"], z["contacts"], z["sample_index"]
            fin = z["finished"] if "finished" in z else np.ones(len(si), bool)
            ntok = z["n_generated_tokens"] if "n_generated_tokens" in z else np.zeros(len(si), np.int32)
        except Exception:  # a corrupt npz marks the batch incomplete; it is reported in flags
            flags["incomplete_batches"].append(f.name); continue
        for k, s in enumerate(si):
            if int(s) in seen:
                flags["duplicate_samples"] += 1; continue
            seen.add(int(s)); hashes.add(chash)
            parts.append((int(s), con[off[k]:off[k + 1]], bool(fin[k]), int(ntok[k])))
    if not parts:
        return None
    if len(hashes) > 1:
        raise ValueError(f"{d}: the samples come from {len(hashes)} run configs "
                         f"(config_hash {sorted(map(str, hashes))}); delete the batches of the old config")
    parts.sort(key=lambda t: t[0])
    si = np.array([p[0] for p in parts], np.int64)
    lens = np.array([len(p[1]) for p in parts], np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    contacts = (np.concatenate([p[1] for p in parts]).astype(np.int32).reshape(-1, 2)
                if lens.sum() else np.zeros((0, 2), np.int32))
    flags["gaps"] = bool(si[-1] != len(si) - 1)
    return RawSamples(si, offsets, contacts, np.array([p[2] for p in parts]),
                      np.array([p[3] for p in parts], np.int32), flags)


def sample_pair_index(raw: RawSamples, L: int, iu, ju):
    """Per-sample deduplicated, symmetrised, in-universe contacts as (sample_rank, universe_idx).
    sample_rank is the rank in sorted sample_index order, so first-n subsets are ``rank < n``.
    Contacts outside the universe (sep<6, unresolved) are dropped; their count is returned."""
    if raw.contacts.size and (raw.contacts.min() < 0 or raw.contacts.max() >= L):
        raise ValueError("contact index out of range for protein length")
    sid = np.repeat(np.arange(raw.n, dtype=np.int64), np.diff(raw.offsets))
    a = np.minimum(raw.contacts[:, 0], raw.contacts[:, 1]).astype(np.int64)
    b = np.maximum(raw.contacts[:, 0], raw.contacts[:, 1]).astype(np.int64)
    keep = a != b
    key = np.unique(sid[keep] * (L * L) + a[keep] * L + b[keep])  # dedupe within sample
    sid, code = key // (L * L), key % (L * L)
    u = pair_codes(iu, ju, L)
    idx = np.searchsorted(u, code)
    idx_c = np.minimum(idx, max(len(u) - 1, 0))
    valid = (idx < len(u)) & (u[idx_c] == code) if len(u) else np.zeros(len(code), bool)
    return sid[valid], idx[valid], int((~valid).sum())


def counts_upto(sid, idx, n: int, U: int) -> np.ndarray:
    """count_ij over the first n samples (nested subsets)."""
    sel = sid < n
    return np.bincount(idx[sel], minlength=U).astype(np.uint16 if n < 65535 else np.int32)


def sample_matrix(sid, idx, n_samples: int, U: int) -> sp.csr_matrix:
    """Sparse [n_samples, U] 0/1 indicator matrix (for within-protein rollout bootstrap)."""
    return sp.csr_matrix((np.ones(len(sid), np.float32), (sid, idx)), shape=(n_samples, U))


# ----------------------------------------------------------------------------- pairs table
def pairs_frame(iu, ju, counts, n_samples, y) -> pd.DataFrame:
    return pd.DataFrame({
        "i": iu.astype(np.uint16), "j": ju.astype(np.uint16),
        "count": np.asarray(counts).astype(np.uint16),
        "n_samples": np.full(len(iu), n_samples, np.uint16),
        "p": (np.asarray(counts) / n_samples).astype(np.float32),
        "y": np.asarray(y, np.uint8)})


def write_pairs(path, df: pd.DataFrame):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", index=False)


def hist_from_counts(counts, y, N: int) -> np.ndarray:
    """[N+1, 2] histogram: hist[k, 0/1] = number of y=0/1 pairs with count k (p=k/N)."""
    c = np.asarray(counts, np.int64)
    if c.size and c.max() > N:
        raise ValueError("count exceeds N")
    return np.bincount(c * 2 + np.asarray(y, np.int64), minlength=2 * (N + 1)).reshape(N + 1, 2).astype(np.float64)


def hist_from_pairs_file(path, N: int | None = None) -> tuple[np.ndarray, int]:
    df = pd.read_parquet(path, columns=["count", "n_samples", "y"])
    N = int(df["n_samples"].iloc[0]) if N is None else N
    return hist_from_counts(df["count"].to_numpy(), df["y"].to_numpy(), N), N
