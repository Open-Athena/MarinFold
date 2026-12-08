# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np, pytest, torch
from exp375 import runner
from exp375.schema import BatchResult
from exp375.stepparse import parse_steps, F_KEPT, F_DUP, F_NEAR, F_INVALID, F_RETRACT
from exp375.inference import RolloutEngine, Sampling, StepObserver
from exp375.steps import Boot

# positions 100..119 -> seq idx 0..19 (identity ring offset)
PM = {100 + i: i for i in range(20)}


def toks(*stmts):
    out = []
    for k, a, b in stmts:
        out += [f"<{k}>", f"<p{a}>", f"<p{b}>"]
    return out + ["<end>"][:0]


def test_order_and_flags():
    t = toks(("contact", 119, 100), ("contact", 100, 102), ("contact", 105, 112), ("contact", 100, 119),
             ("contact", 5, 112), ("contact", 101, 110), ("retract", 101, 110), ("contact", 110, 101))
    a, final = parse_steps(t, PM)
    assert list(a["st_tok"]) == [0, 3, 6, 9, 12, 15, 18, 21]      # emission order, token positions
    assert list(a["st_i"]) == [0, 0, 5, 0, -1, 1, 1, 1] and list(a["st_j"])[:3] == [19, 2, 12]
    f = a["st_flag"]
    assert f[1] & F_NEAR and f[4] & F_INVALID and f[3] & F_DUP and f[6] & F_RETRACT
    assert not f[5] & F_KEPT and f[7] & F_KEPT and f[0] & F_KEPT and not f[3] & F_KEPT
    assert final == [(0, 19), (1, 10), (5, 12)] or final == [(0, 19), (1, 9), (5, 12)]
    # kept statements == final set, in emission order is preserved among kept
    kept = [(int(a["st_i"][i]), int(a["st_j"][i])) for i in range(len(f)) if f[i] & F_KEPT]
    assert sorted(kept) == final and kept[0] == (0, 19)


def test_observer_unchanged_and_logprobs():
    torch.manual_seed(0)
    obs = StepObserver(); B, V = 3, 11
    scores = [torch.randn(B, V) for _ in range(4)]
    scores[0][:, :2] = -float("inf")
    ids = torch.zeros(B, 5, dtype=torch.long); toks_ = []
    for s in scores:
        before = s.clone()
        out = obs(ids, s)
        assert out is s and torch.equal(s, before)
        nxt = torch.multinomial(torch.softmax(s, -1), 1).squeeze(1); toks_.append(nxt)
        ids = torch.cat([ids, nxt[:, None]], 1)
    lp, ent = obs.finalize(toks_[-1])
    assert lp.shape == ent.shape == (4, B) and torch.isfinite(ent).all()
    for t, s in enumerate(scores):
        ref = torch.log_softmax(s, -1)
        assert torch.allclose(lp[t], ref.gather(1, toks_[t][:, None]).squeeze(1), atol=1e-6)
        assert torch.allclose(ent[t], -(ref.exp() * ref.nan_to_num(neginf=0)).sum(-1), atol=1e-5)


def fake_result(idx):
    n = len(idx); rng = np.random.default_rng(idx[0]); z = np.zeros(n, np.int32)
    ntok = rng.integers(3, 9, n); sk = rng.integers(0, 3, n)
    toff = np.concatenate([[0], np.cumsum(ntok)]); soff = np.concatenate([[0], np.cumsum(sk)])
    s = dict(tok_offsets=toff, tok_id=np.zeros(toff[-1], np.uint16), tok_logprob=np.zeros(toff[-1], np.float16),
             tok_entropy=np.ones(toff[-1], np.float16), st_offsets=soff,
             st_kind=np.zeros(soff[-1], np.uint8), st_pos_a=np.zeros(soff[-1], np.int16), st_pos_b=np.zeros(soff[-1], np.int16),
             st_tok=np.zeros(soff[-1], np.int32), st_i=np.zeros(soff[-1], np.int32), st_j=np.zeros(soff[-1], np.int32),
             st_flag=np.full(soff[-1], 64, np.uint8))
    return BatchResult(np.array(idx, np.int64), np.zeros(n + 1, np.int64), np.zeros((0, 2), np.int32), ntok.astype(np.int32),
                       np.ones(n, bool), z, z, z, z, [f"e{i}" for i in idx], {}, steps=s)


def test_step_recording_refuses_warped_sampling():
    # generate() applies the temperature after StepObserver, so the record would be of the T=1 distribution
    with pytest.raises(ValueError, match="record_steps"):
        RolloutEngine(None, sampling=Sampling(temperature=0.7), record_steps=True)


CFG = dict(batch_size=4, base_seed=7, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
           min_seq_separation=6, model_revision="rev", dtype="bfloat16", device="cpu", record_steps=True)


def test_roundtrip_and_resume(tmp_path):
    calls = []
    def gen(pid, seq, idx, bs, bseed):
        calls.append(idx[0]); return fake_result(idx)
    root = tmp_path / "raw_samples_steps"
    st = runner.run_protein("P", "A" * 20, 10, CFG, gen, root, logs=tmp_path / "l", verbose=False)
    assert st["generated"] == 3 and st["completed"] == 10
    d = runner.protein_dir(root, 1.0, "P")
    with np.load(d / "batch_00000.npz") as z:
        assert z["tok_offsets"][-1] == len(z["tok_id"]) and z["tok_logprob"].dtype == np.float16
        assert z["st_offsets"][-1] == len(z["st_kind"]) and "offsets" in z.files
    st2 = runner.run_protein("P", "A" * 20, 10, CFG, gen, root, logs=tmp_path / "l", verbose=False)
    assert st2["skipped"] == 3 and st2["generated"] == 0
    # corrupt one batch -> only that one regenerated
    (d / "batch_00001.npz").write_bytes(b"junk")
    st3 = runner.run_protein("P", "A" * 20, 10, CFG, gen, root, logs=tmp_path / "l", verbose=False)
    assert st3["generated"] == 1 and calls[-1] == 4


def test_bootstrap_and_analysis_helpers():
    V = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 2.0]])
    m, lo, hi = Boot(3, 500, 0).mean_ci(V)
    assert np.allclose(m, [3.0, 2.0]) and lo[0] <= 3 <= hi[0]
    assert Boot(3, 500, 0).W.sum(1).tolist() == [3.0] * 500
