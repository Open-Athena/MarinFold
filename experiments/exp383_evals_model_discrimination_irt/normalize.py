"""Post-hoc explicit-choice parsing sensitivity; never change collection receipts.

Motivated by wrapper-only format failures in initial requests, not by keyed
accuracy. Accept only an entire fenced JSON object or an entire bare A/B/C/D
letter (optionally a trailing period). Never search free-form reasoning for an
answer, invoke a repair model, change attribution, or score a truncated final.
Strict original exports remain the primary frozen-contract record.
"""

import argparse
import csv
import json
import re
from pathlib import Path

from collect import classify, result_path
from prepare import PROFILE, canonical, sha

FENCE = re.compile(r"\s*```(?:json)?[ \t]*\r?\n(?P<body>[\s\S]*?)\r?\n```\s*", re.IGNORECASE)
LETTER = re.compile(r"\s*([ABCD])\.?\s*")


def explicit_choice(content: str) -> tuple[str, str] | None:
    """Return unambiguous normalized JSON plus a fixed wrapper label, or abstain."""
    fenced = FENCE.fullmatch(content)
    if fenced:
        return fenced["body"], "markdown_json_fence"
    letter = LETTER.fullmatch(content)
    if letter:
        return json.dumps({"choice": letter[1]}), "bare_choice_letter"
    return None


def normalize(root: Path, original: Path, output: Path) -> dict:
    """Create a separately labeled export from immutable, attributed raw replies."""
    if output.resolve() in (original.resolve(), root.resolve()):
        raise ValueError("Sensitivity must not overwrite original exports or receipts")
    protocol_raw = (root / "protocol.json").read_bytes()
    protocol = json.loads(protocol_raw)
    cohort = (root / "cohort.json").read_bytes()
    if sha(cohort) != protocol["cohort_sha256"] or protocol["profile"] != PROFILE:
        raise ValueError("Wrong cohort or collection profile")
    items = json.loads(cohort)
    with (original / "responses.csv").open() as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or []) + ["strict_original_status", "parsing_sensitivity"]
        rows = list(reader)
    converted = {}
    for row in rows:
        row["strict_original_status"] = row["status"]
        row["parsing_sensitivity"] = "unchanged"
        if row["status"] != "format_failure":
            continue
        i, m = int(row["item"]), int(row["model"])
        raw = json.loads(result_path(root, i, m).read_bytes())
        if (
            raw["protocol_sha256"] != sha(protocol_raw)
            or raw["status"] != "format_failure"
            or raw["item"] != i
            or raw["model"] != m
        ):
            raise ValueError("Original evidence attribution mismatch")
        payload = raw["payload"]
        message = payload["choices"][0]["message"]
        if not isinstance(message.get("content"), str):
            continue
        change = explicit_choice(message["content"])
        if change is None:
            continue
        content, label = change
        altered = {**payload, "choices": [{**payload["choices"][0], "message": {**message, "content": content}}]}
        status, score = classify(altered, items[i], protocol["panel"][m])
        if status != "graded":
            continue
        row.update(status=status, score=score, parsing_sensitivity=label)
        converted[label] = converted.get(label, 0) + 1
    output.mkdir(parents=True, exist_ok=False)
    with (output / "responses.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "items.csv").write_bytes((original / "items.csv").read_bytes())
    summary = {
        "status": "posthoc_explicit_choice_sensitivity_not_frozen_primary",
        "collection_protocol_sha256": sha(protocol_raw),
        "strict_export_sha256": sha((original / "responses.csv").read_bytes()),
        "normalizer_code_sha256": sha(Path(__file__).read_bytes()),
        "rows": len(rows),
        "converted_by_wrapper": converted,
        "model_calls": 0,
        "original_receipts_modified": False,
        "restriction": "wrapper-only decoding, same attribution/usage/natural-termination requirements",
        "motivation": "format categories in initial requests; not a pre-registered primary scoring rule",
    }
    (output / "parsing_sensitivity.json").write_bytes(canonical(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(normalize(args.campaign, args.original, args.output)))


if __name__ == "__main__":
    main()
