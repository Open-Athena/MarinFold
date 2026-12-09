"""Freeze user-requested Cβ8 and direct-coordinate pilots on the original eight targets."""

import hashlib
import subprocess

from protocol import (
    MODEL_SPECS,
    ROOT,
    digest,
    make_variant_request,
    read_json,
    write_json,
)


def main() -> None:
    """Save request digests before inference or inspection of new scores."""
    targets = read_json(ROOT / "data/targets.json")
    pilot = [t for t in targets if t["stage"] == "pilot"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for stage in ("cb8", "structure"):
        path = ROOT / f"data/{stage}_protocol.json"
        if path.exists():
            raise FileExistsError(path)
        write_json(path, {
            "version": 1, "stage": stage, "max_tokens": 65536,
            "models": MODEL_SPECS, f"{stage}_cap_usd": 100,
            "shared_budget": {"cap_usd": 100, "stages": ["round2", "cb8", "structure"]},
            "targets_sha256": digest(targets), "target_stems": [t["stem"] for t in pilot],
            "git_revision": revision, "n_completions": 1,
            "system_prompt_sha256": hashlib.sha256((ROOT / f"{stage}_prompt.txt").read_bytes()).hexdigest(),
            "request_sha256": {t["stem"]: {m: digest(make_variant_request(t["input_seq"], m, stage, 65536))
                                             for m in MODEL_SPECS} for t in pilot},
            "definition": ("CB distance <=8 angstrom; CA for glycine; sequence separation >=6"
                           if stage == "cb8" else "Complete sequence-indexed CA trace in angstroms"),
            "selection": "Original eight pilot targets, including failures; no score-based target selection",
            "reasoning_effort": "high", "tools": False, "python_execution": False,
        })


if __name__ == "__main__":
    main()
