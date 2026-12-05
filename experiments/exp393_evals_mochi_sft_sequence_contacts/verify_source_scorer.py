"""Cross-check every nonempty Mochi file with the original pinned exp389 scorer."""

import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

from prepare import ROOT, SOURCE_SHA, sha256
from score import load_truth, read_contacts, score_pairs


def main() -> None:
    """Require full-precision agreement before interpreting the low observed scores."""
    source = subprocess.check_output([
        "git", "show", f"{SOURCE_SHA}:experiments/exp389_evals_llm_agent_sequence_contacts/score.py",
    ], cwd=ROOT)
    truth = load_truth()
    errors = []
    files = 0
    with tempfile.TemporaryDirectory(prefix="exp393-source-scorer-") as temporary:
        path = Path(temporary) / "reference.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("exp393_reference_scorer", path)
        assert spec is not None and spec.loader is not None
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        for path in sorted((ROOT / "artifacts/mochi").glob("*/contacts.txt")):
            pairs = read_contacts(path)
            if not pairs:
                continue
            outcome = json.loads((path.parent / "outcome.json").read_text())
            files += 1
            for mode in ("native", "full"):
                record = truth[mode][outcome["stem"]]
                actual = score_pairs(pairs, record)
                expected = reference.score_pairs(pairs, record)
                for span in ("all", "long"):
                    for cut in ("L/5", "L/2", "L"):
                        errors.append(abs(actual[f"{span}_{cut.replace('/', '')}"] - expected[span, cut]))
    report = {"source_revision": SOURCE_SHA, "source_scorer_sha256": sha256(source),
              "nonempty_files": files, "precision_values_checked": len(errors),
              "max_absolute_error": max(errors), "all_match": max(errors) < 1e-12}
    (ROOT / "data/source_scorer_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["all_match"]:
        raise ValueError(f"Original scorer disagreement: {report}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
