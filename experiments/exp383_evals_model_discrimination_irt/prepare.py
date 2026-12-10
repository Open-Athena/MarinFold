"""Freeze a private, provisional MCQ cohort without contacting a solver.

Input files must be the hash-verified gamma v3 projection. The public protocol
contains only source hashes, counts, decoding controls and public model routes;
private task identities, prompts, reference keys and URLs stay in the cohort.
This is a key-agreement diagnostic, never a scientific/rights approval.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

MANIFEST_SHA = "71b61d7fe84f94a0c12b0531e108cbeb8b2de2cd41e3133ddb032f0c1bb47c4f"
TASKS_SHA = "d3668d55069220f1f7f4000d95b4f27bf9983bb0b644bc2cc27c0334191a7df3"
MAPPING_SHA = "ecd2aa72799660bb28b53b87a246ebf5246a1be1d9df470e04a6d5338b108137"
PROFILE = "exp383-private-one-shot-key-agreement-v1"


def canonical(value: Any) -> bytes:
    """Encode a stable, finite JSON value."""
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_once(path: Path, data: bytes) -> None:
    """Write immutable bytes; allow an identical preparation to be repeated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Refusing to change frozen artifact")
        return
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("Frozen source hash mismatch")
    return data


def source_components(mappings: list[dict]) -> dict[str, str]:
    """Join shared page URLs, archived bytes and exact passages before splitting."""
    parent: dict[str, str] = {}
    identities = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    for row in mappings:
        url = urlsplit(row["source_page_url"])
        if url.scheme != "https" or not url.netloc:
            raise ValueError("Unexpected source-page identity")
        address = url.netloc.lower() + url.path.rstrip("/") + ("?" + url.query if url.query else "")
        keys = ["url:" + address, "page:" + row["source_page_sha256"], "passage:" + row["passage_sha256"]]
        identities[row["task_id"]] = keys[0]
        for key in keys[1:]:
            a, b = find(keys[0]), find(key)
            parent[max(a, b)] = min(a, b)
    return {task_id: find(key) for task_id, key in identities.items()}


def select_items(tasks: list[dict], mappings: list[dict], count: int, seed: int) -> list[dict]:
    """Select by identity hash, never model outcomes, and group whole source pages."""
    by_id = {row["task_id"]: row for row in mappings}
    if len(by_id) != len(mappings) or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate private identity")
    if {t["id"] for t in tasks} != set(by_id) or not 1 <= count <= len(tasks):
        raise ValueError("Inconsistent source population or cohort size")
    components = source_components(mappings)
    ordered = sorted(tasks, key=lambda t: sha(f"{PROFILE}:{seed}:{t['id']}".encode()))[:count]
    rows = []
    for ordinal, task in enumerate(ordered):
        mapping = by_id[task["id"]]
        if mapping["rights_cleared"] or mapping["expert_validated"]:
            raise ValueError("Source approval state changed; freeze a separate study")
        if not {"not-training-ready", "rights-unreviewed"}.issubset(task["tags"]):
            raise ValueError("Missing provisional-source labels")
        events = task["context"]["events"]
        if len(events) != 1 or events[0]["role"] != "user" or not isinstance(events[0]["content"], str):
            raise ValueError("Expected one self-contained user prompt")
        prompt = events[0]["content"]
        if len(prompt.encode()) > 8000:
            raise ValueError("Unexpected prompt size; do not truncate")
        order = mapping["shuffled_to_original_indices"]
        if sorted(order) != [0, 1, 2, 3] or not 0 <= mapping["original_correct_index"] < 4:
            raise ValueError("Invalid frozen option permutation")
        expected = chr(65 + order.index(mapping["original_correct_index"]))
        if expected != mapping["shuffled_correct_letter"]:
            raise ValueError("Frozen key remapping mismatch")
        group = components[task["id"]]
        rows.append(
            {
                "ordinal": ordinal,
                "task_id": task["id"],
                "prompt": prompt,
                "key": expected,
                "source_identity": group,
                "source_page_sha256": mapping["source_page_sha256"],
            }
        )
    groups = {value: i for i, value in enumerate(sorted({r["source_identity"] for r in rows}))}
    return [{**r, "group": groups[r["source_identity"]]} for r in rows]


def make_panel(prices: list[dict], endpoint_dir: Path) -> list[dict]:
    """Freeze supported provider routes and conservative per-request billing reserves."""
    if len(prices) != 16 or len({r["model"] for r in prices}) != 16:
        raise ValueError("Expected 16 distinct respondent models")
    panel = []
    for ordinal, row in enumerate(prices):
        data = json.loads((endpoint_dir / ("irt-prices-" + row["model"].replace("/", "--") + ".json")).read_bytes())
        endpoints = [e for e in data["data"]["endpoints"] if e["tag"] == row["provisional_provider_tag"]]
        if len(endpoints) != 1:
            raise ValueError("Pinned provider endpoint absent or ambiguous")
        endpoint = endpoints[0]
        supported = endpoint["supported_parameters"]
        parameter = "max_tokens" if "max_tokens" in supported else "max_completion_tokens"
        if not {parameter, "temperature", "top_p"}.issubset(supported):
            raise ValueError("Provider cannot honor the frozen decoding profile")
        if endpoint["max_completion_tokens"] < 16384 or endpoint["context_length"] < 32768:
            raise ValueError("Provider cannot honor generous completion/context allowances")
        pricing = endpoint["pricing"]
        # Cache-write rates can exceed ordinary input rates. No cache discount is assumed.
        input_rates = [
            Decimal(str(v)) for k, v in pricing.items() if k == "prompt" or k.startswith("input_cache_write")
        ]
        quote = {
            "prompt": str(pricing["prompt"]),
            "completion": str(pricing["completion"]),
            "input_reserve_rate": str(max(input_rates)),
            "request": str(pricing.get("request", "0")),
        }
        if Decimal(str(row["input_per_million"])) != Decimal(quote["prompt"]) * 1000000:
            raise ValueError("Provider input price changed")
        if Decimal(str(row["output_per_million"])) != Decimal(quote["completion"]) * 1000000:
            raise ValueError("Provider output price changed")
        panel.append(
            {
                "ordinal": ordinal,
                "model": row["model"],
                "provider_tag": endpoint["tag"],
                "provider_name": endpoint["provider_name"],
                "endpoint_name": endpoint["name"],
                "endpoint_model_id": endpoint["model_id"],
                "quantization": endpoint["quantization"],
                "context_length": endpoint["context_length"],
                "max_tokens": 16384,
                "completion_parameter": parameter,
                "pricing": quote,
            }
        )
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--endpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=383)
    args = parser.parse_args()
    os.umask(0o077)
    manifest = json.loads(checked(args.source_dir / "manifest.json", MANIFEST_SHA))
    tasks = [json.loads(line) for line in checked(args.source_dir / "taskspecs.jsonl", TASKS_SHA).splitlines()]
    mappings = [
        json.loads(line) for line in checked(args.source_dir / "option-mappings.jsonl", MAPPING_SHA).splitlines()
    ]
    if len(tasks) != 630 or manifest["task_sha256"] != TASKS_SHA or manifest["mapping_sha256"] != MAPPING_SHA:
        raise ValueError("Unexpected source projection")
    items = select_items(tasks, mappings, args.count, args.seed)
    cohort = canonical(items)
    panel = make_panel(json.loads(args.prices.read_bytes()), args.endpoint_dir)
    protocol = {
        "profile": PROFILE,
        "cohort_sha256": sha(cohort),
        "source_task_sha256": TASKS_SHA,
        "source_mapping_sha256": MAPPING_SHA,
        "seed": args.seed,
        "items": len(items),
        "source_groups": len({r["group"] for r in items}),
        "panel": panel,
        "temperature": 0,
        "top_p": 1,
        "attempts_per_pair": 1,
        "tools": False,
        "student_proxy_model_ordinal": 5,
        "grouping": "connected components of page URL, archived page SHA and exact passage SHA",
        "dispatch_ceiling_usd": "80",
        "absolute_authorized_usd": "100",
        "scientifically_validated": False,
        "rights_cleared": False,
        "grading": "strict-single-choice-json; decoded-key-agreement-primary; format-zero-sensitivity",
        "format_failures_primary": "missing",
        "truncation_primary": "missing",
        "reasoning": "provider-default; retained privately when returned; included in billing",
        "code_sha256": {
            name: sha(Path(__file__).with_name(name).read_bytes()) for name in ("prepare.py", "collect.py")
        },
    }
    write_once(args.output / "cohort.json", cohort)
    write_once(args.output / "protocol.json", canonical(protocol))
    print(
        json.dumps(
            {
                "items": len(items),
                "models": len(panel),
                "physical_pairs": len(items) * len(panel),
                "source_groups": protocol["source_groups"],
                "cohort_sha256": sha(cohort),
                "prompt_bytes_max": max(len(r["prompt"].encode()) for r in items),
                "key_position_counts": dict(sorted(Counter(r["key"] for r in items).items())),
                "paid_calls": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
