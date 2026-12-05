"""Freeze the exact inputs and archived baselines from Sergey's PR #392."""

import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SOURCE_SHA = "017a83f68cd940af5cd521e41d61f7977c68b034"
SOURCE_DIR = "experiments/exp389_evals_llm_agent_sequence_contacts"
VARIANT_DIR = "experiments/exp391_evals_llm_agent_contact_prompt_variants"
HF_REVISION = "96d028eef7a242973471fdf2a2db5497b7ff9f4c"


def sha256(data: bytes) -> str:
    """Return a content digest."""
    return hashlib.sha256(data).hexdigest()


def source(path: str) -> bytes:
    """Read a file at the immutable upstream revision."""
    return subprocess.check_output(["git", "show", f"{SOURCE_SHA}:{path}"], cwd=REPO)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows with a common schema."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "prompts").mkdir(exist_ok=True)
    records = []
    for relative, output, kind in [
        (f"{SOURCE_DIR}/prompts/var_core.txt", "prompts/var_core.txt", "bytes"),
        (f"{SOURCE_DIR}/data/targets.csv", "data/targets.csv", "test_csv"),
        (f"{SOURCE_DIR}/data/sessions.csv", "data/baseline_sessions.csv", "test_csv"),
        (f"{SOURCE_DIR}/data/per_protein.csv", "data/baseline_per_protein.csv", "test_csv"),
        (f"{SOURCE_DIR}/data/marinfold_reference.csv", "data/marinfold_reference.csv", "bytes"),
        (f"{VARIANT_DIR}/data/per_protein.csv", "data/prompt_variant_per_protein.csv", "test_csv"),
        (f"{SOURCE_DIR}/data/truth_confind_full.jsonl", "data/truth_full.jsonl", "truth"),
        ("experiments/exp245_evals_foldbench_held_out_monomers/data/gt_universe_foldbench_monomers.jsonl",
         "data/truth_native.jsonl", "truth"),
    ]:
        content = source(relative)
        target = ROOT / output
        if kind == "test_csv":
            rows = [row for row in csv.DictReader(io.StringIO(content.decode())) if row["type"] == "test"]
            write_csv(target, rows)
        elif kind == "truth":
            wanted = {row["target"] for row in csv.DictReader((ROOT / "data/targets.csv").open())}
            lines = [line for line in content.splitlines() if json.loads(line)["stem"] in wanted]
            assert len(lines) == len(wanted) == 20
            target.write_bytes(b"\n".join(lines) + b"\n")
        else:
            target.write_bytes(content)
        records.append({"source": relative, "source_sha256": sha256(content),
                        "output": output, "output_sha256": sha256(target.read_bytes())})
    targets = list(csv.DictReader((ROOT / "data/targets.csv").open()))
    assert len(targets) == len({row["target"] for row in targets}) == 20
    truths = [{json.loads(line)["stem"]: json.loads(line) for line in (ROOT / f"data/truth_{mode}.jsonl").read_text().splitlines()}
              for mode in ("native", "full")]
    for row in targets:
        assert int(row["L"]) == len(row["sequence"])
        assert row["anon_id"] == "protein_" + hashlib.sha1(row["target"].encode()).hexdigest()[:6]
        for truth in truths:
            record = truth[row["target"]]
            assert record["L"] == int(row["L"])
            assert all(0 <= i < int(row["L"]) for i in record["resolved"])
        assert truths[0][row["target"]]["resolved"] == truths[1][row["target"]]["resolved"]
    manifest = {"source_repository": "Open-Athena/MarinFold", "source_revision": SOURCE_SHA,
                "source_pr": 392, "baseline_prediction_dataset": "sokrypton/marinfold-llm-agent-contacts",
                "baseline_prediction_revision": HF_REVISION, "targets": 20, "files": records}
    (ROOT / "data/source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Frozen 20 targets, exact prompt, two truths and archived baselines.")


if __name__ == "__main__":
    main()
