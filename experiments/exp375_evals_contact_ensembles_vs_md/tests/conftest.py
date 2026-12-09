# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from exp375.config import Paths


def make_synth(root, lengths=(40, 50, 60), N=64, batch=32, seed=0, temps=(None,), md=False):
    rng = np.random.default_rng(seed)
    p = Paths(root)
    for d in (p.reference, p.raw):
        d.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, L in enumerate(lengths):
        pid = f"syn{k}_A"
        resolved = np.ones(L, bool); resolved[:2] = False
        ii, jj = np.triu_indices(L, 6)
        ok = resolved[ii] & resolved[jj]
        ii, jj = ii[ok], jj[ok]
        ref = rng.choice(len(ii), size=max(5, len(ii) // 15), replace=False)
        refpairs = np.stack([ii[ref], jj[ref]], 1).astype(np.int32)
        np.savez(p.reference / f"{pid}.npz", pairs=refpairs, degree=np.ones(len(refpairs), np.float32), resolved=resolved)
        q = np.full(len(ii), 0.03); q[ref] = 0.7
        rows.append(dict(protein_id=pid, pdb_id=f"syn{k}", chain="A", sequence="A" * L, length=L, source="synthetic",
                         split="pilot", fold_familiarity=["familiar", "unfamiliar", "familiar"][k % 3], notes=""))
        if md:
            p.reference_md.mkdir(parents=True, exist_ok=True); p.reference_af2.mkdir(parents=True, exist_ok=True)
            fq = np.where(rng.random(len(ii)) < 0.15, rng.beta(2, 5, len(ii)), 0.0); fq[ref] = rng.uniform(0.4, 1, len(ref))
            fq = np.round(fq * 600) / 600; nz = fq > 0
            np.savez(p.reference_md / f"{pid}.npz", pairs=np.stack([ii[nz], jj[nz]], 1).astype(np.int32),
                     freq=fq[nz].astype(np.float32), n_frames=600)
            af = ref[rng.random(len(ref)) < 0.8]
            np.savez(p.reference_af2 / f"{pid}.npz", pairs=np.stack([ii[af], jj[af]], 1).astype(np.int32),
                     degree=np.ones(len(af), np.float32), resolved=resolved)
        for t in temps:
            d = (p.raw if t is None else p.with_temperature(t).raw) / pid; d.mkdir(parents=True, exist_ok=True)
            qt = q if t is None else np.clip(q ** (1.0 / t) if t > 0 else q, 0, 1)
            for b in range(N // batch):
                cons, off = [], [0]
                for s in range(batch):
                    m = rng.random(len(ii)) < qt
                    c = np.stack([ii[m], jj[m]], 1)
                    flip = rng.random(len(c)) < 0.3
                    c[flip] = c[flip][:, ::-1]                      # symmetric duplicates / reversed order
                    c = np.concatenate([c, c[:2], [[5, 7]]])         # duplicates + a sep<6 pair (must be dropped)
                    cons.append(c); off.append(off[-1] + len(c))
                f = d / f"batch_{b:05d}.npz"
                np.savez(f, offsets=np.array(off, np.int64), contacts=np.concatenate(cons).astype(np.int32),
                         sample_index=np.arange(b * batch, (b + 1) * batch, dtype=np.int64),
                         seed=np.arange(batch, dtype=np.int64), n_generated_tokens=np.full(batch, 100, np.int32),
                         finished=np.ones(batch, bool))
                sha = hashlib.sha256(f.read_bytes()).hexdigest()
                f.with_suffix(".json").write_text(json.dumps(dict(sha256=sha, config_hash="abc", model_revision="rev0", dtype="float32", device="cpu")))
    pd.DataFrame(rows).to_parquet(p.proteins, index=False)
    (p.raw / "manifest.json").write_text(json.dumps({r["protein_id"]: dict(completed=N, target=N) for r in rows}))
    (p.configs).mkdir(exist_ok=True)
    return p


@pytest.fixture
def synth_root(tmp_path):
    return make_synth(tmp_path).root
