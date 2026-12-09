# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Torch-free containers shared by inference.py, runner.py and tests."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class BatchResult:
    sample_index: np.ndarray        # int64 [n]
    offsets: np.ndarray             # int64 [n+1]
    contacts: np.ndarray            # int32 [sum, 2]  i<j, 0-based, deduped, |i-j|>=6
    n_generated_tokens: np.ndarray  # int32 [n] tokens generated incl. <end> if emitted
    finished: np.ndarray            # bool [n] emitted <end> before max_new_tokens
    n_statements: np.ndarray        # int32 [n] distinct parsed <contact> statements (pre-filter)
    n_dropped_near: np.ndarray      # int32 [n] pairs with 0<|i-j|<6 dropped
    n_dropped_invalid: np.ndarray   # int32 [n] self-pairs / positions outside the sequence ring
    n_duplicates: np.ndarray        # int32 [n] repeated pairs collapsed
    doc_entry_ids: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    steps: dict | None = None       # REVISION 2 step-wise arrays (see docs/CONTRACT.md), optional
