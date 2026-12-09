# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Paths, hashing and provenance helpers shared by the analysis modules."""

import hashlib
import json
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

MIN_SEP = 6  # eligible pairs: j - i >= MIN_SEP (contacts-v1 definition, see docs/CONTRACT.md)
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_DIR = DEFAULT_ROOT.parents[1]  # the MarinFold repo root: <repo>/experiments/<this experiment>


@dataclass(frozen=True)
class Paths:
    """Experiment layout. ``data`` holds the inputs and the summary tables, ``plots`` the figures.
    With ``temperature`` set, raw samples, summary tables and figures are namespaced by sampling
    condition: raw_samples/T{t:.2f}/..., data/T{t:.2f}/..., plots/T{t:.2f}/..."""
    root: Path = DEFAULT_ROOT
    temperature: float | None = None

    @property
    def tag(self): return None if self.temperature is None else f"T{self.temperature:.2f}"
    def with_temperature(self, t): return replace(self, temperature=t)
    def _ns(self, base): return base if self.tag is None else base / self.tag

    @property
    def data(self): return self.root / "data"
    @property
    def proteins(self): return self.data / "proteins.parquet"
    @property
    def reference(self): return self.data / "reference"
    @property
    def reference_md(self): return self.data / "reference_md"
    @property
    def reference_af2(self): return self.data / "reference_af2"
    @property
    def raw(self): return self._ns(self.root / "raw_samples")
    @property
    def summaries(self): return self._ns(self.root / "data")
    @property
    def pairs(self): return self.summaries / "pairs"
    @property
    def figures(self): return self._ns(self.root / "plots")
    @property
    def configs(self): return self.root / "configs"


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def git_commit(path) -> str | None:
    """HEAD commit of the git repo at ``path``, or None when ``path`` is not in a repo or git is absent."""
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):  # no git binary, or git timed out: provenance stays empty
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None
