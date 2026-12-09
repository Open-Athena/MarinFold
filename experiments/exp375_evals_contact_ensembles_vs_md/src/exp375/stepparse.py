# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Torch-free, order-preserving parse of one rollout's token stream (Experiment B, REVISION 2).

Uses upstream's own statement regex / fold semantics (contacts_v1.read) on the SAME text the
runner parses (" ".join of per-token strings == tokenizer.decode, verified by the engine), but keeps
every <contact>/<retract> statement in emission order with flags instead of folding to a sorted set.
"""
import numpy as np
from marinfold.document_structures.contacts_v1.read import _STATEMENT_RE, live_contacts

# st_flag bits
F_INVALID = 1      # position not in the sequence ring, or self pair (a==b / same residue)
F_NEAR = 2         # 0 < |i-j| < min_sep, dropped
F_DUP = 4          # <contact> re-asserting a pair that is live at that moment (redundant)
F_REEMIT = 8       # <contact> re-asserting a previously retracted pair
F_RETRACT = 16     # statement is a <retract>
F_RETRACT_ABSENT = 32  # <retract> of a pair not live
F_KEPT = 64        # this contact statement is the one that put the pair into the FINAL contact set
KIND_CONTACT, KIND_RETRACT = 0, 1


def parse_steps(tok_strs: list[str], pos_map: dict, min_sep: int = 6):
    """Return (dict of per-statement arrays, final sorted seq-index contact set as list of (lo,hi))."""
    starts, c = {}, 0
    for t, s in enumerate(tok_strs):
        starts[c] = t
        c += len(s) + 1
    text = " ".join(tok_strs)
    kind, pa, pb, tok, si, sj, flag = [], [], [], [], [], [], []
    live: dict = {}          # canonical position pair -> statement idx that made it live
    retracted: set = set()
    for m in _STATEMENT_RE.finditer(text):
        k = KIND_CONTACT if m.group(1) == "contact" else KIND_RETRACT
        a, b = int(m.group(2)), int(m.group(3))
        p = (a, b) if a <= b else (b, a)
        ia, ib = pos_map.get(a), pos_map.get(b)
        f = 0
        lo = hi = -1
        if ia is None or ib is None or ia == ib:
            f |= F_INVALID
        else:
            lo, hi = (ia, ib) if ia < ib else (ib, ia)
            if hi - lo < min_sep:
                f |= F_NEAR
        idx = len(kind)
        if k == KIND_CONTACT:
            if p in live:
                f |= F_DUP
            else:
                if p in retracted:
                    f |= F_REEMIT
                live[p] = idx
            retracted.discard(p)
        else:
            f |= F_RETRACT
            if p in live:
                del live[p]; retracted.add(p)
            else:
                f |= F_RETRACT_ABSENT
        kind.append(k); pa.append(a); pb.append(b); tok.append(starts.get(m.start(), -1))
        si.append(lo); sj.append(hi); flag.append(f)
    flag = np.array(flag, np.uint8)
    final = set()
    for p, idx in live.items():
        if not flag[idx] & (F_INVALID | F_NEAR):
            flag[idx] |= F_KEPT
            final.add((int(si[idx]), int(sj[idx])))
    # safety: must agree with upstream fold on the same text
    assert {pp for pp in live} == set(live_contacts(text)), "fold mismatch vs upstream"
    arrs = dict(st_kind=np.array(kind, np.uint8), st_pos_a=np.array(pa, np.int16),
                st_pos_b=np.array(pb, np.int16), st_tok=np.array(tok, np.int32),
                st_i=np.array(si, np.int32), st_j=np.array(sj, np.int32), st_flag=flag)
    return arrs, sorted(final)


STEP_KEYS = ["st_kind", "st_pos_a", "st_pos_b", "st_tok", "st_i", "st_j", "st_flag"]
TOK_KEYS = ["tok_id", "tok_logprob", "tok_entropy"]
