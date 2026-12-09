# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""CLI: uv run python -m exp375.analyze --split pilot --temperature 1.0"""
import argparse
from pathlib import Path

from .config import DEFAULT_ROOT, Paths
from .report import run_analysis


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--temperature", type=float, nargs="*", default=None,
                    help="sampling temperature(s); reads raw_samples/T{t:.2f}, writes data/T{t:.2f}")
    ap.add_argument("--n", type=int, default=None, help="samples per protein (default: min(1000, min available))")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rollout-reps", type=int, default=100)
    ap.add_argument("--no-verify", action="store_true", help="skip sha256 sidecar verification")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    for t in (a.temperature or [None]):
        p = Paths(Path(a.root)).with_temperature(t)
        r = run_analysis(p, a.split, a.n, a.B, a.seed, rollout_reps=a.rollout_reps,
                         verify=not a.no_verify, make_plots=not a.no_plots)
        print(f"[{p.tag}] analysed {len(r['ids'])} proteins at N={r['N']}; excluded {len(r['excluded'])}; see {r['summaries']}/REPORT.md")


if __name__ == "__main__":
    main()
