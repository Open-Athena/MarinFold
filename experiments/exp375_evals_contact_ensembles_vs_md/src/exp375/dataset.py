# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Dataset + reference-contact builder for the exp375 reproduction.

CLI (all steps idempotent):
    uv run python -m exp375.dataset build            # index -> splits -> proteins.parquet + length_distribution.json
    uv run python -m exp375.dataset fetch --split intermediate
    uv run python -m exp375.dataset reference --split intermediate [--workers 2]

See docs/DATASET.md. Downloaded files are untrusted data: they are only parsed
(csv / gemmi / pyconfind), never executed.
"""

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from marinfold.document_structures.contacts_v1.parse import analyze_structure
import csv
import gemmi
import mdtraj
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "atlas"
PARSABLE_URL = "https://www.dsimb.inserm.fr/ATLAS/api/parsable"
ANALYSIS_URL = "https://www.dsimb.inserm.fr/ATLAS/api/ATLAS/analysis/{pid}"
INFO_TSV = RAW / "parsable" / "ATLAS_parsable_latest" / "2023_03_09_ATLAS_info.tsv"

# contacts-v1 definition, verified against upstream:
#   marinfold/document_structures/contacts_v1/generate.py: contact kept iff
#   (seq_j - seq_i) >= min_seq_separation (=6) and degree >= min_contact_degree (=0.001)
#   (experiments/exp82_*/build_rollout_rows.py: `d >= MIN_DEG and (j - i) >= MIN_SEP`).
MIN_DEGREE = 0.001
MIN_SEP = 6

SEED = 375
N_FULL, N_INTER, N_PILOT, N_BENCH = 506, 50, 10, 1
MAX_LEN_FULL = 1024      # AlphaFlow's ATLAS length cap (issue #376 section 2); reconstruction choice
MAX_LEN_TABLE = 400     # reconstruction choice: keeps 600-frame pyconfind affordable
MAX_LEN_PILOT = 250      # runtime cap for pilot

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- pure functions (tested)

def contacts_to_pairs(contacts, pos_to_seq, length, min_degree=MIN_DEGREE, min_sep=MIN_SEP):
    """Convert pyconfind-style contacts to canonical reference pairs.

    contacts: iterable of (pos_i, pos_j, degree) where pos_* index pyconfind's residue list.
    pos_to_seq: list/array mapping pyconfind position -> 0-based model sequence index (or -1 if unmappable).
    Returns pairs int32 [K,2] (i<j, j-i>=min_sep, degree>=min_degree, duplicates collapsed
    keeping the max degree), degree float32 [K], sorted lexicographically.
    """
    best: dict[tuple[int, int], float] = {}
    for pi, pj, d in contacts:
        a, b = int(pos_to_seq[pi]), int(pos_to_seq[pj])
        if a < 0 or b < 0 or a == b:
            continue
        if a > b:
            a, b = b, a
        if b >= length or (b - a) < min_sep or d < min_degree:
            continue
        if d > best.get((a, b), -1.0):
            best[(a, b)] = float(d)
    keys = sorted(best)
    pairs = np.array(keys, dtype=np.int32).reshape(-1, 2)
    deg = np.array([best[k] for k in keys], dtype=np.float32)
    return pairs, deg


def map_residues(residues, sequence):
    """Map pyconfind residues (objects with .resnum, .resname) to 0-based sequence indices.

    ATLAS structures are renumbered 1..L (author numbering lives in *_corresp.tsv), so
    index = resnum - 1. A residue is mapped only if the index is in range and its 1-letter
    code equals sequence[index]; otherwise -1. Returns (pos_to_seq, resolved[L], n_mismatch).
    """
    L = len(sequence)
    pos_to_seq, resolved, mism = [], np.zeros(L, bool), 0
    for r in residues:
        k = int(r.resnum) - 1
        if 0 <= k < L and THREE2ONE.get(r.resname, "X") == sequence[k] and not resolved[k]:
            pos_to_seq.append(k)
            resolved[k] = True
        else:
            pos_to_seq.append(-1)
            mism += 1
    return pos_to_seq, resolved, mism


# ---------------------------------------------------------------- HTTP range access to ATLAS zips

class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (lets us pull 3 small files out of a 65 MB zip)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if self.pos >= end:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b)); b[: len(d)] = d; return len(d)


def fetch_entry(pid: str) -> dict:
    """Fetch {pid}.pdb and {pid}_corresp.tsv (+ record sha256) from the ATLAS analysis zip."""
    d = RAW / "entries" / pid
    meta_p = d / "fetch.json"
    if meta_p.exists() and f"{pid}_pLDDT.tsv" in json.loads(meta_p.read_text())["files"]:
        return json.loads(meta_p.read_text())
    d.mkdir(parents=True, exist_ok=True)
    url = ANALYSIS_URL.format(pid=pid)
    rf = RangeFile(url)
    meta = {"url": url, "zip_size_bytes": rf.size, "download_date": dt.date.today().isoformat(), "files": {}}
    with zipfile.ZipFile(io.BufferedReader(rf, 1 << 16)) as z:
        names = {Path(n).name: n for n in z.namelist()}
        meta["zip_members"] = {n: z.getinfo(n).file_size for n in z.namelist()}
        for fn in (f"{pid}.pdb", f"{pid}_corresp.tsv", f"{pid}_pLDDT.tsv"):
            (d / fn).write_bytes(z.read(names[fn]))      # plain write; never extract by member path
            meta["files"][fn] = sha256_file(d / fn)
    meta_p.write_text(json.dumps(meta, indent=1))
    return meta


# ---------------------------------------------------------------- index / splits

def load_index() -> pd.DataFrame:
    df = pd.read_csv(INFO_TSV, sep="\t")
    df = df.rename(columns={"PDB": "protein_id"})
    df["pdb_id"] = df.protein_id.str.split("_").str[0]
    df["chain"] = df.protein_id.str.split("_").str[1]
    return df


def fetch_plddt(pids, workers=8):
    """ATLAS-shipped AF2 pLDDT per residue (mean) for each id; downloads small members via HTTP range.

    A download gets three attempts, and the third failure propagates. A missing value would remove
    the protein from the stratification in `select_splits`, and the seeded splits would then change
    with the state of the network."""

    def one(pid):
        for attempt in range(3):
            try:
                fetch_entry(pid)
                break
            except Exception:  # noqa: BLE001  a download can fail for a moment: wait, then try again
                if attempt == 2:
                    raise
                time.sleep(2)
        rows = (RAW / "entries" / pid / f"{pid}_pLDDT.tsv").read_text().split("\n")[1:]
        return pid, float(np.mean([float(r.split("\t")[1]) for r in rows if r.strip()]))
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, pids))


def select_splits(df: pd.DataFrame, seed: int = SEED, plddt: dict | None = None) -> pd.DataFrame:
    """Seeded reconstruction of nested splits.

    benchmark(1) < pilot(10) < pilot30 < intermediate(50) < table80 < full(506).
    Pool: valid sequence, 30<=L<=1024, ONE chain per PDB entry (first in sorted id order).
    full: random 506 of the pool (rng seed `seed`).
    table80/pilot30 candidates: full members with L<=MAX_LEN_TABLE; 2x2 strata =
      rigid/flexible (ATLAS avg_RMSF below/above candidate median) x
      easy/hard (mean ATLAS-shipped AF2 pLDDT above/below candidate median; MSA-free difficulty proxy).
      table80 = 20 per stratum, pilot30 = 8,8,7,7 per stratum nested in table80, intermediate = pilot30 + 20 more from table80.
    pilot(10) = 10 length-stratified pilot30 members with L<=250; benchmark = the pilot member closest to L=70.
    """
    pool = df[(df.length.between(30, MAX_LEN_FULL)) & df.sequence.notna()
              & df.sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+")].copy()
    assert (pool.sequence.str.len() == pool.length).all()
    pool = pool.drop_duplicates("pdb_id", keep="first").sort_values("protein_id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    full = pool.iloc[np.sort(rng.choice(len(pool), N_FULL, replace=False))].copy().reset_index(drop=True)
    rng2 = np.random.default_rng(seed + 1)
    full["mean_plddt"] = full.protein_id.map(plddt) if plddt else np.nan
    if not plddt:   # first pass: only the seeded full draw is needed
        return full
    cand = full[(full.length <= MAX_LEN_TABLE) & full.mean_plddt.notna()].copy()
    cand["flex"] = np.where(cand.avg_RMSF > cand.avg_RMSF.median(), "flexible", "rigid")
    cand["diff"] = np.where(cand.mean_plddt >= cand.mean_plddt.median(), "easy", "hard")
    cand["stratum"] = cand.flex + "/" + cand["diff"]
    t80, p30 = [], []
    for k, (st, g) in enumerate(sorted(cand.groupby("stratum"))):
        ids = list(rng2.permutation(sorted(g.protein_id))[:20])
        t80 += ids
        p30 += ids[: (8 if k < 2 else 7)]
    extra = [i for i in t80 if i not in p30]
    inter = set(p30) | set(rng2.permutation(extra)[:20])
    elig = full[full.protein_id.isin(p30) & (full.length <= MAX_LEN_PILOT)].sort_values("length").reset_index(drop=True)
    pilot_ids = set(elig.iloc[_stratified(elig.length.values, N_PILOT, rng2)].protein_id)
    pil = full[full.protein_id.isin(pilot_ids)]
    bench_id = (pil.assign(d=(pil.length - 70).abs()).sort_values(["d", "protein_id"]).protein_id.iloc[0])
    full["stratum"] = full.protein_id.map(cand.set_index("protein_id").stratum)
    full["in_full"] = True
    full["in_table80"] = full.protein_id.isin(t80)
    full["in_intermediate"] = full.protein_id.isin(inter)
    full["in_pilot30"] = full.protein_id.isin(p30)
    full["in_pilot"] = full.protein_id.isin(pilot_ids)
    full["in_benchmark"] = full.protein_id == bench_id
    full["split"] = np.select(
        [full.in_benchmark, full.in_pilot, full.in_pilot30, full.in_intermediate, full.in_table80],
        ["benchmark", "pilot", "pilot30", "intermediate", "table80"], "full")
    return full.sort_values(["length", "protein_id"]).reset_index(drop=True)


def _stratified(sorted_vals, n, rng):
    """Pick n indices, one from each of n equal-count bins of an already length-sorted array."""
    n = min(n, len(sorted_vals))
    edges = np.linspace(0, len(sorted_vals), n + 1).astype(int)
    return np.array([rng.integers(edges[k], max(edges[k] + 1, edges[k + 1])) for k in range(n)])


NOTE = ("RECONSTRUCTION: original 80/506-protein list not recoverable; seeded sample (seed=%d) from ATLAS "
        "index 2023_03_09_ATLAS_info.tsv, 30<=L<=1024, one chain per PDB entry. See docs/DATASET.md." % SEED)


def build(args=None):
    df = load_index()
    # pLDDT needed for stratification: fetch for the (seed-determined) full draw
    pre = select_splits(df)
    plddt = fetch_plddt(pre[pre.length <= MAX_LEN_TABLE].protein_id)
    sel = select_splits(df, plddt=plddt)
    out = pd.DataFrame({
        "protein_id": sel.protein_id, "pdb_id": sel.pdb_id, "chain": sel.chain,
        "sequence": sel.sequence, "length": sel.length.astype(int),
        "source": "ATLAS 2023_03_09 index (www.dsimb.inserm.fr/ATLAS); sequence = ATLAS starting-structure residues",
        "split": sel.split, "fold_familiarity": pd.Series([None] * len(sel), dtype=object),
        "notes": NOTE,
        "in_benchmark": sel.in_benchmark, "in_pilot": sel.in_pilot,
        "in_intermediate": sel.in_intermediate, "in_pilot30": sel.in_pilot30, "in_table80": sel.in_table80,
        "in_full": sel.in_full, "stratum": sel.stratum, "mean_plddt_atlas": sel.mean_plddt,
        "ecod_architecture": sel.ECOD_architecture, "avg_RMSF": sel.avg_RMSF,
        "pdb_resolution": sel.PDB_resolution, "refinement_method": sel.refinement_method,
    })
    (ROOT / "data").mkdir(exist_ok=True)
    out.to_parquet(ROOT / "data" / "proteins.parquet", index=False)
    L = out.length.values
    q = np.percentile(L, [0, 25, 50, 75, 90, 95, 100]).tolist()
    dist = {
        "n": int(len(L)), "min": int(L.min()), "q25": q[1], "median": q[2], "q75": q[3], "p90": q[4],
        "p95": q[5], "max": int(L.max()), "mean": float(L.mean()), "sum": int(L.sum()),
        "n_le_100": int((L <= 100).sum()), "n_le_250": int((L <= 250).sum()),
        "n_le_500": int((L <= 500).sum()), "n_gt_500": int((L > 500).sum()),
        "hist_edges": list(range(0, 1100, 100)),
        "hist_counts": np.histogram(L, bins=list(range(0, 1100, 100)))[0].tolist(),
        "lengths_by_split": {s: sorted(out[out["in_" + s]].length.astype(int).tolist())
                             for s in ("benchmark", "pilot", "pilot30", "intermediate", "table80", "full")},
        "protein_lengths": dict(zip(out.protein_id, out.length.astype(int).tolist())),
        "seed": SEED,
    }
    p = ROOT / "data" / "dataset"
    p.mkdir(parents=True, exist_ok=True)
    (p / "length_distribution.json").write_text(json.dumps(dist, indent=1))
    write_raw_manifest()
    print(out.split.value_counts().to_dict(), "length quartiles", q)
    return out


def write_raw_manifest():
    z = RAW / "ATLAS_parsable_latest.zip"
    m = {"parsable_url": PARSABLE_URL, "parsable_zip_sha256": sha256_file(z) if z.exists() else None,
         "parsable_zip_last_modified_header": "Sun, 10 Nov 2024 12:34:26 GMT",
         "index_tsv": str(INFO_TSV.relative_to(ROOT)),
         "index_tsv_sha256": sha256_file(INFO_TSV),
         "license": "CC-BY-NC 4.0 (ATLAS)", "download_date": "2026-11-14"}
    (RAW / "MANIFEST.json").write_text(json.dumps(m, indent=1))


# ---------------------------------------------------------------- reference contacts

def compute_reference(pid: str, sequence: str, outdir: Path) -> dict:

    outdir.mkdir(parents=True, exist_ok=True)
    meta = fetch_entry(pid)
    pdb = RAW / "entries" / pid / f"{pid}.pdb"
    t0 = time.time()
    a = analyze_structure(pdb)
    pos_to_seq, resolved, mism = map_residues(a.residues, sequence)
    pairs, deg = contacts_to_pairs([(c.seq_i, c.seq_j, c.degree) for c in a.contacts], pos_to_seq, len(sequence))
    dt_s = time.time() - t0
    # corresp: gap/modelled flags (informational; ATLAS rebuilt gaps so coordinates exist)
    rows = list(csv.DictReader(open(RAW / "entries" / pid / f"{pid}_corresp.tsv"), delimiter="\t"))
    flags = {k: int(sum(int(r[k]) for r in rows)) for k in ("gap", "hetatm", "corrected", "no_fullbb", "no_ca")}
    tmp = outdir / f"{pid}.npz.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, pairs=pairs, degree=deg, resolved=resolved)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, outdir / f"{pid}.npz")
    side = {
        "protein_id": pid, "source_url": meta["url"], "member": f"{pid}.pdb", "download_date": meta["download_date"],
        "pdb_sha256": meta["files"][f"{pid}.pdb"], "corresp_sha256": meta["files"][f"{pid}_corresp.tsv"],
        "npz_sha256": sha256_file(outdir / f"{pid}.npz"),
        "definition": {"tool": "marinfold contacts_v1.parse.analyze_structure (pyconfind, native_only=True, defaults)",
                       "min_degree": MIN_DEGREE, "min_degree_op": ">=", "min_seq_sep": MIN_SEP, "min_seq_sep_op": "j-i >= 6",
                       "index_space": "0-based = ATLAS renumbered residue number - 1"},
        "n_residues_in_structure": len(a.residues), "length": len(sequence),
        "n_resolved": int(resolved.sum()), "n_unmapped_or_mismatched": mism, "n_pairs": int(len(pairs)),
        "chain_mapping": "ATLAS structure has a single chain (no chain id in PDB); numbering 1..L; "
                         "author numbering in corresp.tsv (not used for indexing)",
        "corresp_flag_counts": flags, "pyconfind_seconds": round(dt_s, 2),
    }
    (outdir / f"{pid}.json").write_text(json.dumps(side, indent=1))
    return side


# ---------------------------------------------------------------- MD frame frequencies f_ij

MD_REPS = ("R1", "R2", "R3")
MD_STRIDE = 5          # 3 replicates x 1000 frames / 5 = 600 frames ("600 frames per protein" in issue #375)


def download_analysis_zip(pid: str) -> Path:
    d = RAW / "entries" / pid
    d.mkdir(parents=True, exist_ok=True)
    z = d / f"{pid}_analysis.zip"
    if z.exists() and (d / "analysis_zip.json").exists():
        return z
    url = ANALYSIS_URL.format(pid=pid)
    tmp = z.with_suffix(".tmp")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, z)
    (d / "analysis_zip.json").write_text(json.dumps(
        {"url": url, "sha256": sha256_file(z), "size": z.stat().st_size, "download_date": dt.date.today().isoformat()}))
    return z


def frame_counts(args):
    """Worker: pyconfind on a chunk of frames; returns dict {(seq_i, seq_j): n_frames_in_contact} and n frames."""
    pdb, coords, sequence = args
    st = gemmi.read_structure(str(pdb))
    atoms = [a for r in st[0][0] for a in r]
    assert len(atoms) == coords.shape[1], (len(atoms), coords.shape)
    counts: dict = {}
    pos_to_seq = None
    for xyz in coords:
        k = 0
        for res in st[0][0]:
            for at in res:
                at.pos = gemmi.Position(*[float(v) for v in xyz[k]]); k += 1
        a = analyze_structure(st)
        if pos_to_seq is None:
            pos_to_seq, _, _ = map_residues(a.residues, sequence)
        pairs, _ = contacts_to_pairs([(c.seq_i, c.seq_j, c.degree) for c in a.contacts], pos_to_seq, len(sequence))
        for i, j in pairs:
            counts[(int(i), int(j))] = counts.get((int(i), int(j)), 0) + 1
    return counts, len(coords)


def compute_md(pid: str, sequence: str, workers: int = 4) -> dict:
    t0 = time.time()
    zpath = download_analysis_zip(pid)
    t_dl = time.time() - t0
    d = RAW / "entries" / pid
    pdb = d / f"{pid}.pdb"
    if not pdb.exists():
        fetch_entry(pid)
    frames, used = [], []
    with zipfile.ZipFile(zpath) as z:
        names = {Path(n).name: n for n in z.namelist()}
        for rep in MD_REPS:
            tmp = d / f"_{rep}.xtc"
            tmp.write_bytes(z.read(names[f"{pid}_{rep}.xtc"]))
            t = mdtraj.load_xtc(str(tmp), top=str(pdb))
            if t.n_frames == 1001:      # xtc includes the t=0 frame; keep the 1000 production frames
                t = t[1:]
            t = t[MD_STRIDE - 1::MD_STRIDE]   # original frames 5,10,...,1000 -> 200
            tmp.unlink()
            frames.append(t.xyz * 10.0)       # nm -> Angstrom
            used.append({"replicate": rep, "n_frames_total_stride_applied": int(t.n_frames), "stride": MD_STRIDE})
    X = np.concatenate(frames).astype(np.float32)
    chunks = np.array_split(X, max(1, min(workers * 2, len(X) // 10)))
    counts: dict = {}
    n = 0
    with ProcessPoolExecutor(workers) as ex:
        for c, k in ex.map(frame_counts, [(pdb, ch, sequence) for ch in chunks]):
            n += k
            for key, v in c.items():
                counts[key] = counts.get(key, 0) + v
    keys = sorted(counts)
    pairs = np.array(keys, dtype=np.int32).reshape(-1, 2)
    freq = np.array([counts[k] / n for k in keys], dtype=np.float32)
    out = ROOT / "data" / "reference_md"
    out.mkdir(parents=True, exist_ok=True)
    tmpf = out / f"{pid}.npz.tmp"
    with open(tmpf, "wb") as f:
        np.savez_compressed(f, pairs=pairs, freq=freq, n_frames=np.int64(n))
        f.flush(); os.fsync(f.fileno())
    os.replace(tmpf, out / f"{pid}.npz")
    side = {"protein_id": pid, "n_frames": n, "replicates": used, "frame_selection":
            "every 5th production frame (5,10,...,1000; t=0 frame dropped) of each of 3 replicates' analysis-zip xtc (1000 frames/100 ns, 100 ps/frame) = 200/replicate; "
            "RECONSTRUCTION of '600 frames per protein'", "source_zip": json.loads((d / "analysis_zip.json").read_text()),
            "definition": {"min_degree": MIN_DEGREE, "op": ">=", "min_seq_sep": MIN_SEP}, "n_pairs_f_gt_0": int(len(pairs)),
            "seconds_total": round(time.time() - t0, 1), "seconds_download": round(t_dl, 1), "workers": workers,
            "npz_sha256": sha256_file(out / f"{pid}.npz")}
    (out / f"{pid}.json").write_text(json.dumps(side, indent=1))
    return side


def md(split: str, workers: int, max_n: int | None = None, force: bool = False):
    df = pd.read_parquet(ROOT / "data" / "proteins.parquet")
    df = df[df["in_" + split]].sort_values("length")
    if max_n:
        df = df.head(max_n)
    for r in df.itertuples():
        if not force and (ROOT / "data" / "reference_md" / f"{r.protein_id}.json").exists():
            continue
        try:
            s = compute_md(r.protein_id, r.sequence, workers)
            print(r.protein_id, r.length, s["n_frames"], s["seconds_total"], "s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(r.protein_id, "FAILED", repr(e), flush=True)


# ---------------------------------------------------------------- per-frame MD contact maps (md-frames)

def pack_frames(frame_codes, L):
    """frame_codes: list (per frame) of int64 arrays of pair codes i*L+j. Returns (U_pairs int32 [K,2], packed uint8 [F, ceil(K/8)]).
    U = union of contacts over all frames (sorted by code). Bits are np.packbits(axis=1) (big bit order) of the [F,K] bool matrix."""
    F = len(frame_codes)
    U = np.unique(np.concatenate(frame_codes)) if F and sum(len(c) for c in frame_codes) else np.zeros(0, np.int64)
    M = np.zeros((F, len(U)), bool)
    for f, c in enumerate(frame_codes):
        M[f, np.searchsorted(U, c)] = True
    pairs = np.stack([U // L, U % L], 1).astype(np.int32).reshape(-1, 2)
    return pairs, np.packbits(M, axis=1)


def unpack_frames(packed, n_pairs):
    """Inverse of the packing: bool [F, n_pairs]."""
    return np.unpackbits(packed, axis=1, count=n_pairs).astype(bool)


def load_md_frames(pid: str, root: Path | None = None):
    """Returns dict: pairs [K,2], M bool [F,K], replicate int8 [F], time_ns float32 [F], frame_index int32 [F], length."""
    z = np.load((root or ROOT / "data" / "reference_md_frames") / f"{pid}.npz")
    pairs = z["pairs"]
    return {"pairs": pairs, "M": unpack_frames(z["packed"], len(pairs)), "replicate": z["replicate"],
            "time_ns": z["time_ns"], "frame_index": z["frame_index"], "length": int(z["length"])}


def frame_pair_codes(args):
    """Worker: per-frame contact pair codes (i*L+j) for a chunk of frames (same pipeline as frame_counts)."""
    pdb, coords, sequence = args
    L = len(sequence)
    st = gemmi.read_structure(str(pdb))
    atoms = [a for r in st[0][0] for a in r]
    assert len(atoms) == coords.shape[1], (len(atoms), coords.shape)
    out, pos_to_seq = [], None
    for xyz in coords:
        k = 0
        for res in st[0][0]:
            for at in res:
                at.pos = gemmi.Position(*[float(v) for v in xyz[k]]); k += 1
        a = analyze_structure(st)
        if pos_to_seq is None:
            pos_to_seq, _, _ = map_residues(a.residues, sequence)
        pairs, _ = contacts_to_pairs([(c.seq_i, c.seq_j, c.degree) for c in a.contacts], pos_to_seq, L)
        out.append(pairs[:, 0].astype(np.int64) * L + pairs[:, 1])
    return out


def compute_md_frames(pid: str, sequence: str, workers: int = 4) -> dict:
    """Recompute per-frame contact maps with the exact frame selection of compute_md, save packed bit matrix,
    and verify that the frame average reproduces data/reference_md exactly."""
    t0 = time.time()
    zpath = download_analysis_zip(pid)          # no-op when the zip is already local
    t_dl = time.time() - t0
    d = RAW / "entries" / pid
    pdb = d / f"{pid}.pdb"
    if not pdb.exists():
        fetch_entry(pid)
    frames, rep, tns, fidx = [], [], [], []
    with zipfile.ZipFile(zpath) as z:
        names = {Path(n).name: n for n in z.namelist()}
        for r_i, repn in enumerate(MD_REPS):
            tmp = d / f"_{repn}.frames.xtc"
            tmp.write_bytes(z.read(names[f"{pid}_{repn}.xtc"]))
            t = mdtraj.load_xtc(str(tmp), top=str(pdb))
            if t.n_frames == 1001:
                t = t[1:]
            t = t[MD_STRIDE - 1::MD_STRIDE]
            tmp.unlink()
            frames.append(t.xyz * 10.0)
            n = t.n_frames
            fidx.append(np.arange(1, n + 1) * MD_STRIDE)       # production frame number 5,10,...,1000
            tns.append(np.arange(1, n + 1) * MD_STRIDE * 0.1)  # 100 ps/frame
            rep.append(np.full(n, r_i))
    X = np.concatenate(frames).astype(np.float32)
    L = len(sequence)
    t1 = time.time()
    chunks = np.array_split(X, max(1, min(workers * 2, len(X) // 10)))
    codes = []
    with ProcessPoolExecutor(workers) as ex:
        for c in ex.map(frame_pair_codes, [(pdb, ch, sequence) for ch in chunks]):
            codes += c
    t_pc = time.time() - t1
    pairs, packed = pack_frames(codes, L)
    M = unpack_frames(packed, len(pairs))
    # verify against the stored f_ij
    ref = np.load(ROOT / "data" / "reference_md" / f"{pid}.npz")
    f_new = M.mean(0).astype(np.float32)
    rcode = ref["pairs"][:, 0].astype(np.int64) * L + ref["pairs"][:, 1]
    ucode = pairs[:, 0].astype(np.int64) * L + pairs[:, 1]
    same_support = bool(np.array_equal(rcode, ucode))
    max_diff = float(np.abs(f_new - ref["freq"]).max()) if same_support else float("nan")
    out = ROOT / "data" / "reference_md_frames"
    out.mkdir(parents=True, exist_ok=True)
    tmpf = out / f"{pid}.npz.tmp"
    with open(tmpf, "wb") as f:
        np.savez_compressed(f, pairs=pairs, packed=packed, replicate=np.concatenate(rep).astype(np.int8),
                            time_ns=np.concatenate(tns).astype(np.float32),
                            frame_index=np.concatenate(fidx).astype(np.int32),
                            length=np.int64(L), n_pairs=np.int64(len(pairs)))
        f.flush(); os.fsync(f.fileno())
    os.replace(tmpf, out / f"{pid}.npz")
    side = {"protein_id": pid, "n_frames": int(len(codes)), "length": L, "n_union_pairs": int(len(pairs)),
            "layout": "pairs int32[K,2] (i<j, sorted by i*L+j) = union of contacts over frames; packed uint8[F,ceil(K/8)] = "
                      "np.packbits(M[F,K], axis=1) (big-endian bit order; unpack with np.unpackbits(count=K)); "
                      "replicate int8[F] (0..2 = R1..R3); time_ns float32[F] (production time, 100 ps/frame); frame_index int32[F]",
            "frame_selection": "identical to data/reference_md: every 5th production frame (5,...,1000; t=0 dropped) of R1,R2,R3; frames ordered R1,R2,R3 by time",
            "definition": {"min_degree": MIN_DEGREE, "op": ">=", "min_seq_sep": MIN_SEP},
            "source_zip_sha256": json.loads((d / "analysis_zip.json").read_text())["sha256"],
            "verify_vs_reference_md": {"same_pair_support": same_support, "max_abs_diff_f": max_diff},
            "seconds_total": round(time.time() - t0, 1), "seconds_download": round(t_dl, 1),
            "seconds_pyconfind": round(t_pc, 1), "workers": workers, "npz_sha256": sha256_file(out / f"{pid}.npz")}
    (out / f"{pid}.json").write_text(json.dumps(side, indent=1))
    return side


def md_frames(split: str, workers: int, max_n: int | None = None, force: bool = False):
    df = pd.read_parquet(ROOT / "data" / "proteins.parquet")
    df = df[df["in_" + split]].sort_values("length")
    if max_n:
        df = df.head(max_n)
    for r in df.itertuples():
        if not force and (ROOT / "data" / "reference_md_frames" / f"{r.protein_id}.json").exists():
            continue
        try:
            s = compute_md_frames(r.protein_id, r.sequence, workers)
            print(r.protein_id, r.length, s["n_frames"], s["seconds_total"], "s",
                  "verify", s["verify_vs_reference_md"], flush=True)
        except Exception as e:  # noqa: BLE001
            print(r.protein_id, "FAILED", repr(e), flush=True)


# ---------------------------------------------------------------- AlphaFold2 baseline (AFDB by UniProt)

def align_to_uniprot(seq: str, af_seq: str) -> list[int]:
    """ATLAS index -> 1-based UniProt/AFDB residue number (or -1). ATLAS `UnP_num` is NOT usable: it numbers the
    mature chain (signal/pro-peptides removed), not the full UniProt entry. Uses ungapped matching blocks
    (difflib); isolated point mutations between two blocks with the same offset are mapped through."""
    blocks = [m for m in SequenceMatcher(None, af_seq, seq, autojunk=False).get_matching_blocks() if m.size >= 5]
    out = [-1] * len(seq)
    off_at: dict[int, int] = {}
    for m in blocks:
        for k in range(m.size):
            out[m.b + k] = m.a + k + 1
            off_at[m.b + k] = m.a - m.b
    for x, y in zip(blocks, blocks[1:]):
        if x.a - x.b == y.a - y.b:
            for i in range(x.b + x.size, y.b):
                out[i] = i + (x.a - x.b) + 1
    return out


def compute_af2(pid: str, uniprot: str, sequence: str) -> dict:
    """AFDB model for the entry's UniProt accession; contacts via the same upstream path; residues aligned by UniProt number."""
    d = RAW / "entries" / pid
    fetch_entry(pid)
    api = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
    with urllib.request.urlopen(api, timeout=60) as r:
        info = json.loads(r.read())[0]
    url = info["pdbUrl"]
    af = d / f"AF2_{uniprot}.pdb"
    if not af.exists():
        with urllib.request.urlopen(url, timeout=120) as r:
            af.write_bytes(r.read())
    a = analyze_structure(af)
    af_seq = info.get("uniprotSequence", "")
    unp = align_to_uniprot(sequence, af_seq)
    unp2idx = {u: i for i, u in enumerate(unp) if u >= 0}
    pos_to_seq, resolved, n_missing = [], np.zeros(len(sequence), bool), 0
    for r in a.residues:
        k = unp2idx.get(int(r.resnum), -1)
        pos_to_seq.append(k)
        if k >= 0:
            resolved[k] = True
        else:
            n_missing += 1
    pairs, deg = contacts_to_pairs([(c.seq_i, c.seq_j, c.degree) for c in a.contacts], pos_to_seq, len(sequence))
    ident = float(np.mean([af_seq[unp[i] - 1] == sequence[i] for i in np.flatnonzero(resolved)
                           if 0 < unp[i] <= len(af_seq)] or [np.nan]))
    out = ROOT / "data" / "reference_af2"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{pid}.npz", pairs=pairs, degree=deg, resolved=resolved)
    side = {"protein_id": pid, "uniprot": uniprot, "afdb_api": api, "pdb_url": url, "model_version": info.get("latestVersion"),
            "model_created": info.get("modelCreatedDate"), "pdb_sha256": sha256_file(af), "download_date": dt.date.today().isoformat(),
            "residue_alignment": "ATLAS sequence aligned to the UniProt sequence by difflib matching blocks (>=5, point mutations bridged); seq-sep applied in ATLAS index space",
            "n_resolved": int(resolved.sum()), "length": len(sequence), "n_pairs": int(len(pairs)),
            "identity_to_atlas_sequence_on_resolved": ident,
            "caveat": "AFDB model (current version) is used as the AlphaFold2 baseline; ATLAS ships only AF2 pLDDT, not coordinates"}
    (out / f"{pid}.json").write_text(json.dumps(side, indent=1))
    return side


def af2(split: str, force: bool = False):
    df = pd.read_parquet(ROOT / "data" / "proteins.parquet")
    idx = load_index().set_index("protein_id")
    for r in df[df["in_" + split]].sort_values("length").itertuples():
        if not force and (ROOT / "data" / "reference_af2" / f"{r.protein_id}.json").exists():
            continue
        try:
            s = compute_af2(r.protein_id, idx.loc[r.protein_id, "UniProt"], r.sequence)
            print(r.protein_id, s["n_resolved"], r.length, round(s["identity_to_atlas_sequence_on_resolved"], 3), flush=True)
        except Exception as e:  # noqa: BLE001
            print(r.protein_id, "FAILED", repr(e), flush=True)


def _ref_worker(a):
    pid, seq, outdir = a
    try:
        s = compute_reference(pid, seq, Path(outdir))
        return pid, s["pyconfind_seconds"], None
    except Exception as e:  # noqa: BLE001
        return pid, None, repr(e)


def reference(split: str, workers: int = 2, max_n: int | None = None):
    df = pd.read_parquet(ROOT / "data" / "proteins.parquet")
    df = df[df["in_" + split]].sort_values("length")
    if max_n:
        df = df.head(max_n)
    outdir = ROOT / "data" / "reference"
    todo = [(r.protein_id, r.sequence, str(outdir)) for r in df.itertuples()
            if not (outdir / f"{r.protein_id}.json").exists()]
    print(f"{len(todo)} to compute ({len(df) - len(todo)} cached)")
    with ProcessPoolExecutor(workers) as ex:
        for pid, secs, err in ex.map(_ref_worker, todo):
            print(pid, secs, err or "ok", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="exp375.dataset")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    for n in ("fetch", "reference", "md", "md-frames", "af2"):
        p = sp.add_parser(n)
        p.add_argument("--split", default="intermediate", choices=["benchmark", "pilot", "pilot30", "intermediate", "table80", "full"])
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--max-n", type=int, default=None)
        p.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build()
    elif a.cmd == "fetch":
        df = pd.read_parquet(ROOT / "data" / "proteins.parquet")
        for pid in df[df["in_" + a.split]].protein_id:
            fetch_entry(pid)
    elif a.cmd == "af2":
        af2(a.split, a.force)
    elif a.cmd == "md-frames":
        md_frames(a.split, a.workers, a.max_n, a.force)
    elif a.cmd == "md":
        md(a.split, a.workers, a.max_n, a.force)
    else:
        reference(a.split, a.workers, a.max_n)


if __name__ == "__main__":
    main()
