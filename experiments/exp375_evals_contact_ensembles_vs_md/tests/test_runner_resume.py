# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import json, numpy as np, pytest
from exp375 import runner
from exp375.schema import BatchResult

CFG = dict(batch_size=4, base_seed=7, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
           min_seq_separation=6, model_revision="rev", dtype="bfloat16", device="cpu")
SEQ = "MQIFVKTLTGKTITLEV"


class Fake:
    def __init__(self): self.calls = []; self.fail_on = set()

    def __call__(self, pid, seq, idx, base_seed, bseed):
        self.calls.append((idx[0], bseed))
        if idx[0] in self.fail_on:
            raise RuntimeError("boom")
        rng = np.random.default_rng(bseed)  # content depends only on bseed
        cs, off = [], [0]
        for _ in idx:
            k = int(rng.integers(0, 5))
            c = np.sort(rng.integers(0, 17, (k, 2)), axis=1).astype(np.int32).reshape(-1, 2)
            cs.append(c); off.append(off[-1] + len(c))
        n = len(idx); z = np.zeros(n, np.int32)
        return BatchResult(np.array(idx, np.int64), np.array(off, np.int64), np.concatenate(cs),
                           np.full(n, 10, np.int32), np.ones(n, bool), z, z, z, z,
                           [f"e{i}" for i in idx], {})


def run(tmp_path, gen, N=10, cfg=CFG):
    return runner.run_protein("P1", SEQ, N, cfg, gen, tmp_path / "raw", logs=tmp_path / "logs", verbose=False)


def bytes_of(tmp_path):
    d = runner.protein_dir(tmp_path / "raw", 1.0, "P1")
    return {p.name: p.read_bytes() for p in sorted(d.glob("batch_*.npz"))}


def test_fresh_run_layout_and_sidecar(tmp_path):
    g = Fake(); st = run(tmp_path, g)
    assert st["generated"] == 3 and st["completed"] == 10
    d = tmp_path / "raw" / "T1.00" / "P1"
    side = json.loads((d / "batch_00002.json").read_text())
    assert side["sha256"] == runner.sha256_file(d / "batch_00002.npz")
    assert side["temperature"] == 1.0 and side["model_revision"] == "rev"
    assert (side["sample_start"], side["sample_stop"]) == (8, 10)
    assert not list(d.glob("*.tmp*"))
    man = json.loads((tmp_path / "raw" / "manifest.json").read_text())
    assert man["T1.00"]["P1"]["completed"] == 10


def test_resume_skips_valid_and_is_deterministic(tmp_path):
    run(tmp_path, Fake()); before = bytes_of(tmp_path)
    g = Fake(); st = run(tmp_path, g)
    assert st["skipped"] == 3 and g.calls == []
    assert bytes_of(tmp_path) == before


@pytest.mark.parametrize("damage", ["truncate", "flip", "no_sidecar", "no_npz", "bad_sha"])
def test_corrupt_batch_regenerated_identically(tmp_path, damage):
    run(tmp_path, Fake()); before = bytes_of(tmp_path)
    d = tmp_path / "raw" / "T1.00" / "P1"
    npz, js = d / "batch_00001.npz", d / "batch_00001.json"
    if damage == "truncate": npz.write_bytes(npz.read_bytes()[:50])
    elif damage == "flip":
        b = bytearray(npz.read_bytes()); b[len(b) // 2] ^= 0xFF; npz.write_bytes(bytes(b))
    elif damage == "no_sidecar": js.unlink()
    elif damage == "no_npz": npz.unlink()
    else:
        s = json.loads(js.read_text()); s["sha256"] = "0" * 64; js.write_text(json.dumps(s))
    g = Fake(); st = run(tmp_path, g)
    assert [c[0] for c in g.calls] == [4] and st["generated"] == 1 and st["skipped"] == 2
    assert bytes_of(tmp_path) == before  # same batch seed -> same samples


def test_failure_logged_and_other_work_kept(tmp_path):
    g = Fake(); g.fail_on = {4}
    st = run(tmp_path, g)
    assert st["failed"] == [1] and st["generated"] == 2 and st["completed"] == 6
    assert "boom" in (tmp_path / "logs" / "runner_errors.log").read_text()
    g2 = Fake(); st2 = run(tmp_path, g2)   # retry fills the hole only
    assert [c[0] for c in g2.calls] == [4] and st2["completed"] == 10


def test_config_change_invalidates(tmp_path):
    run(tmp_path, Fake())
    g = Fake(); run(tmp_path, g, cfg={**CFG, "dtype": "float32"})
    assert len(g.calls) == 3


def test_extending_n_regenerates_only_partial_tail(tmp_path):
    run(tmp_path, Fake(), N=10)
    g = Fake(); st = run(tmp_path, g, N=16)
    assert [c[0] for c in g.calls] == [8, 12] and st["skipped"] == 2 and st["completed"] == 16


def test_temperature_namespace_and_seed_determinism(tmp_path):
    cfg = {**CFG, "temperature": 0.7}
    runner.run_protein("P1", SEQ, 4, cfg, Fake(), tmp_path / "raw", logs=tmp_path / "l", verbose=False)
    assert (tmp_path / "raw" / "T0.70" / "P1" / "batch_00000.npz").exists()
    assert runner.batch_seed(7, "P1", 0) == runner.batch_seed(7, "P1", 0)
    assert len({runner.batch_seed(7, "P1", k) for k in range(100)}) == 100
    assert runner.batch_seed(7, "P1", 0) != runner.batch_seed(7, "P2", 0)


def test_atomic_write_leaves_old_file_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "x.bin"; runner.atomic_write_bytes(p, b"old")
    monkeypatch.setattr(runner.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError): runner.atomic_write_bytes(p, b"new")
    assert p.read_bytes() == b"old"
