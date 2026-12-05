"""Summarise exp395 from `data/per_target.csv`: the table and the statistics in the README.

    uv run summarise.py              # the README's tables
    uv run summarise.py --paired     # the model-minus-agent paired statistic

The CSV is the experiment's record. Every figure quoted in the README comes out of this script, so a
number in the prose can be re-derived rather than trusted.
"""

import argparse
import csv
import math
import pathlib
import statistics as st

HERE = pathlib.Path(__file__).parent
NF = ["7BPL", "7BPM", "7BPN", "7BPP", "7BQB", "7BQC", "7BQD", "7BQE"]
AGENT = "claude-fable-5-2"
AGENT2 = "gemini-4-neon-high"


def load():
    rows = list(csv.DictReader(open(HERE / "data" / "per_target.csv")))
    for r in rows:
        for k in ("native_L5", "native_L2", "native_L", "full_L5", "seed_sd"):
            r[k] = float(r[k]) if r[k] else None
        r["L"] = int(r["L"])
        r["n_runs"] = int(r["n_runs"])
    return rows


def get(rows, target, predictor, field="native_L5"):
    for r in rows:
        if r["target"] == target and r["predictor"] == predictor:
            return r[field]
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paired", action="store_true")
    a = p.parse_args()
    rows = load()

    cols = [("cf-mfold-x1", "x1"), ("cf-mfold-x8", "x8"), ("cf-mfold-x32", "x32"),
            (AGENT, "fable"), (AGENT2, "neon")]
    print("native truth, P@L/5")
    print("%-7s %4s " % ("target", "L") + " ".join("%7s" % n for _, n in cols))
    acc = {k: [] for k, _ in cols}
    for t in NF:
        L = next(r["L"] for r in rows if r["target"] == t)
        vals = [get(rows, t, k) for k, _ in cols]
        for (k, _), v in zip(cols, vals):
            if v is not None:
                acc[k].append(v)
        print("%-7s %4d " % (t, L) + " ".join("%7s" % ("%.3f" % v if v is not None else "-") for v in vals))
    print("%-7s %4s " % ("mean", "") + " ".join("%7.3f" % st.mean(acc[k]) for k, _ in cols))

    full = [get(rows, t, "cf-mfold-x8", "full_L5") for t in NF]
    print("\ncf-mfold x8 on the FULL ConFind truth: %.3f  (NOT comparable with the columns above)"
          % st.mean(full))

    # 🔴 the ensemble steps, against the noise they have to clear
    per_sd = [get(rows, t, "cf-mfold-x8", "seed_sd") for t in NF]
    print("per-protein seed sd at x8: median %.3f, worst %.3f" % (st.median(per_sd), max(per_sd)))
    print("x1 -> x8  %+.3f     x8 -> x32  %+.3f"
          % (st.mean(acc["cf-mfold-x8"]) - st.mean(acc["cf-mfold-x1"]),
             st.mean(acc["cf-mfold-x32"]) - st.mean(acc["cf-mfold-x8"])))

    if a.paired:
        d = [get(rows, t, "cf-mfold-x8") - get(rows, t, AGENT) for t in NF]
        se = st.stdev(d) / math.sqrt(len(d))
        print("\npaired model - agent: mean %+.3f, sd %.3f, se %.3f -> resolves to +/- %.3f (n=%d)"
              % (st.mean(d), st.stdev(d), se, 2 * se, len(d)))
        print("ratio of means: %.2fx" % (st.mean(acc["cf-mfold-x8"]) / st.mean(acc[AGENT])))


if __name__ == "__main__":
    main()
