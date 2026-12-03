"""Collect per-control qualification diagnostics, with NO provider/model calls.

A failed control is evidence to review, not a model mistake or an inferred task
reward. Task/expected values are never changed to make qualification pass.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

from taskforge.model.content_hash import pretty_json
from taskforge.resources.grading import GradeCandidate, GradingResource
from taskforge.resources.verifier import RoundVerifier

from prepare import canonical, sha, write_once
from science_expansion import validate
from science_run import ToolFactory, engine_for, source_task, spec_for


async def diagnose(root: Path, controller: str) -> None:
    _, cohort, _ = validate(root)
    factory = ToolFactory(root, controller)
    engine = engine_for(factory)
    queue = asyncio.Queue()
    for r in cohort:
        if not (root / "checks" / f"{r['item']:03d}.json").exists():
            queue.put_nowait(r)

    async def worker() -> None:
        verifier = RoundVerifier(engine, 60.0)
        try:
            while not queue.empty():
                r = queue.get_nowait()
                wp = source_task(r)
                spec = spec_for(wp.submission.task, factory, replay=True)
                resource = GradingResource(verifier.grades, "no-inference-control-diagnostic")
                for kind in ("positive", "negative"):
                    c = next(c for c in wp.submission.controls if c.kind == kind)
                    grade = await resource.grade(GradeCandidate(spec, c.candidate))
                    write_once(
                        root / "control_diagnostics" / f"i{r['item']:03d}-{kind}.json",
                        canonical(
                            {
                                "item": r["item"],
                                "control": kind,
                                "expected_met": c.expected.met_by(grade),
                                "grade": json.loads(pretty_json(grade)),
                                "new_paid_calls": 0,
                            }
                        ),
                    )
                print(
                    json.dumps({"item": r["item"], "control_diagnostic": "recorded", "new_paid_calls": 0}), flush=True
                )
        finally:
            await verifier.close()

    await asyncio.gather(*(worker() for _ in range(4)))
    write_once(
        root / "control_diagnostics" / "manifest.json",
        canonical(
            {
                "code_sha256": sha(Path(__file__).read_bytes()),
                "protocol_sha256": sha((root / "protocol.json").read_bytes()),
                "new_paid_calls": 0,
            }
        ),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--controller", default=os.environ.get("IRIS_CONTROLLER_URL"))
    a = p.parse_args()
    if not a.controller:
        raise ValueError("Private controller required")
    asyncio.run(diagnose(a.root, a.controller))


if __name__ == "__main__":
    main()
