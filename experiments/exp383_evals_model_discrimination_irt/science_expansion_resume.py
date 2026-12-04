"""Reviewed scheduler-only continuation; unchanged frozen expansion transport.

This launcher extends the operator's reason vocabulary, not the task/MDP/profile.
The original run function itself excludes every earlier episode intent. Resource
closure/unknown command outcomes remain missing, never replayed model evidence.
"""

import argparse
import asyncio
import json
import os
import re
import subprocess
from pathlib import Path

import taskforge

from prepare import canonical, sha, write_once
from science_continue import assert_no_live_owner
from science_expansion import run, validate
from science_run import NATIVE_COMMIT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument(
        "--reason", choices=("worker_closed_reviewed", "operator_fanout_adjustment"), default="worker_closed_reviewed"
    )
    parser.add_argument("--controller", default=os.environ.get("IRIS_CONTROLLER_URL"))
    args = parser.parse_args()
    if not args.controller or not re.fullmatch(r"[a-z0-9-]+", args.name) or not 1 <= args.concurrency <= 4:
        raise ValueError("Controller, safe name and bounded concurrency required")
    native = Path(taskforge.__file__).resolve().parents[4]
    if subprocess.check_output(["git", "-C", str(native), "rev-parse", "HEAD"], text=True).strip() != NATIVE_COMMIT:
        raise ValueError("Native pin changed")
    subprocess.run(["git", "-C", str(native), "diff", "--quiet"], check=True)
    validate(args.root)
    review = json.loads(args.review.read_bytes())
    if review["active_after"] != 0 or not review["owned_only"]:
        raise ValueError("Only after owned-resource cleanup and explicit review")
    assert_no_live_owner(args.root)
    write_once(
        args.root / "continuations" / f"{args.name}-launcher.json",
        canonical(
            {
                "launcher_sha256": sha(Path(__file__).read_bytes()),
                "review_sha256": sha(args.review.read_bytes()),
                "protocol_sha256": sha((args.root / "protocol.json").read_bytes()),
                "core_or_policy_changed": False,
                "episode_replays": 0,
                "reason": args.reason,
            }
        ),
    )
    with (args.root / "continuations" / f"{args.name}.lock").open("x") as f:
        f.write(str(os.getpid()))
        f.flush()
        os.fsync(f.fileno())
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
