"""Frozen sequence-only request and strict contact-output contract for exp385."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SOURCE = REPO / "experiments/exp245_evals_foldbench_held_out_monomers/data"
MODEL_SPECS = {
    "openai/gpt-6.2-astra": {"route": "openai", "provider": "OpenAI"},
    "anthropic/claude-fable-5.2": {"route": "anthropic", "provider": "Anthropic"},
}


def digest(value: Any) -> str:
    """Hash a JSON-serializable value with stable serialization."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def read_json(path: Path) -> Any:
    """Read a JSON artifact."""
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    """Atomically replace a JSON artifact in its own directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def pair_budget(length: int) -> int:
    """Return a sequence-length-only output budget, independent of reference contacts."""
    return min(2 * length, max(0, (length - 6) * (length - 5) // 2))


def make_request(sequence: str, model: str, max_tokens: int = 32768) -> dict:
    """Construct a fresh, anonymous request without tools or reference information."""
    if not sequence or any(c not in "ACDEFGHIKLMNPQRSTVWYXBZUO" for c in sequence):
        raise ValueError("Invalid amino-acid sequence")
    spec = MODEL_SPECS[model]
    indexed = "\n".join(f"{i + 1}-{min(i + 10, len(sequence))}: {sequence[i:i + 10]}"
                        for i in range(0, len(sequence), 10))
    prompt = (
        f"Sequence length: {len(sequence)}. Number residues from 1.\n"
        f"Sequence in numbered blocks:\n{indexed}\n\n"
        f"Return up to {pair_budget(len(sequence))} distinct contact pairs, aiming to fill "
        "that budget with your best ranked predictions. If you cannot produce the full "
        "list, return what you can; do not repeat pairs. Every pair must be [i,j] with "
        "integer indices 1 <= i < j <= sequence length and j-i >= 6. The order of the "
        "list is the confidence ranking; do not sort by residue number.\n"
        'Return exactly {"contacts": [[i,j], ...], "recognition": "brief disclosure or none"}. '
        "No lookup, tools, code execution, citations, or external prediction services."
    )
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": (ROOT / "system_prompt.txt").read_text()},
            {"role": "user", "content": prompt},
        ],
        "tools": [], "tool_choice": "none", "plugins": [],
        "provider": {
            "only": [spec["route"]], "allow_fallbacks": False, "require_parameters": True,
            "max_price": {"prompt": 8, "completion": 40},
        },
        "reasoning": {"effort": "high", "exclude": True},
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "stream": False,
    }


def response_object(response: dict, model: str) -> dict:
    """Validate serving identity, tool absence and completion before reading JSON."""
    if response.get("error"):
        raise ValueError("in_band_api_error")
    if response.get("model") != model or response.get("provider") != MODEL_SPECS[model]["provider"]:
        raise ValueError("model_or_provider_mismatch")
    choices = response.get("choices", [])
    if len(choices) != 1:
        raise ValueError("choice_count")
    choice = choices[0]
    msg = choice.get("message", {})
    if msg.get("tool_calls") or msg.get("function_call") or msg.get("annotations"):
        raise ValueError("tool_or_retrieval_output")
    if choice.get("finish_reason") != "stop":
        raise ValueError("finish_" + str(choice.get("finish_reason")))
    if msg.get("refusal"):
        raise ValueError("refusal")
    try:
        output = json.loads(msg.get("content") or "")
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("invalid_json") from exc
    if not isinstance(output, dict):
        raise ValueError("output_schema")  # noqa: TRY004 -- malformed provider data
    return output


def make_variant_request(sequence: str, model: str, stage: str, max_tokens: int) -> dict:
    """Build a separately frozen Cβ8 or direct Cα-coordinate request."""
    if stage not in {"cb8", "structure"}:
        raise ValueError(stage)
    request = make_request(sequence, model, max_tokens)
    request["messages"][0]["content"] = (ROOT / f"{stage}_prompt.txt").read_text()
    if stage == "structure":
        indexed = "\n".join(f"{i + 1}-{min(i + 10, len(sequence))}: {sequence[i:i + 10]}"
                            for i in range(0, len(sequence), 10))
        request["messages"][1]["content"] = (
            f"Sequence length: {len(sequence)}. Number residues from 1.\n"
            f"Sequence in numbered blocks:\n{indexed}\n\n"
            f"Predict one complete three-dimensional C-alpha trace with exactly {len(sequence)} "
            "coordinate rows, one per residue in sequence order. Coordinates are Cartesian "
            "angstroms in any consistent frame. Each row is [x,y,z], with finite numeric "
            "values rounded to two decimal places. Preserve all positions including tags "
            "and linkers. Return your best prediction even when uncertain. "
            'Return exactly {"ca_coordinates": [[x,y,z], ...], "recognition": "brief disclosure or none"}. '
            "No lookup, tools, code execution, citations, or external prediction services."
        )
    return request


def parse_structure_response(response: dict, model: str, length: int) -> tuple[list[list[float]], str, dict]:
    """Read row i as residue i; audit omitted tail/excess rows without geometry repair.

    A shorter array is an explicit prefix prediction, never a reason to realign
    coordinates to truth. Scoring must penalize any unpredicted reference residues.
    """
    output = response_object(response, model)
    if set(output) != {"ca_coordinates", "recognition"} or not isinstance(output["recognition"], str):
        raise ValueError("output_schema")
    coords = output["ca_coordinates"]
    if not isinstance(coords, list) or not coords:
        raise ValueError("coordinate_count")
    for row in coords:
        if (not isinstance(row, list) or len(row) != 3
                or any(type(v) not in {int, float} or not math.isfinite(v) for v in row)):
            raise ValueError("invalid_coordinate")
    audit = {"raw_coordinate_count": len(coords), "missing_tail_coordinates": max(0, length - len(coords)),
             "excess_coordinates": max(0, len(coords) - length), "strict_coordinate_compliance": len(coords) == length}
    return coords[:length], output["recognition"], audit


def parse_response(response: dict, model: str, length: int) -> tuple[list[tuple[int, int]], str, dict[str, int]]:
    """Audit ranked pairs, preserving valid first-2L entries and sequence indexing."""
    output = response_object(response, model)
    return parse_contact_object(output, length, pair_budget(length))


def parse_contact_object(output: dict, length: int, limit: int) -> tuple[list[tuple[int, int]], str, dict[str, int]]:
    """Audit a contact list without assuming a particular model serving interface."""
    if not isinstance(output, dict) or set(output) != {"contacts", "recognition"}:
        raise ValueError("output_schema")
    if not isinstance(output["recognition"], str) or not isinstance(output["contacts"], list):
        raise ValueError("output_schema")  # noqa: TRY004 -- malformed model response, not a caller type error
    pairs = output["contacts"]
    if not pairs:
        raise ValueError("pair_count")
    seen: set[tuple[int, int]] = set()
    result = []
    audit = {"raw_pair_count": len(pairs), "noninteger_pairs": 0, "out_of_bounds_pairs": 0,
             "short_separation_pairs": 0, "duplicate_pairs": 0,
             "over_budget_pairs": max(0, len(pairs) - limit)}
    for pair in pairs[:limit]:
        if not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not int for x in pair):
            audit["noninteger_pairs"] += 1
            continue
        i, j = pair
        if not 1 <= i < j <= length:
            audit["out_of_bounds_pairs"] += 1
            continue
        if j - i < 6:
            audit["short_separation_pairs"] += 1
            continue
        if (i, j) in seen:
            audit["duplicate_pairs"] += 1
            continue
        seen.add((i, j))
        result.append((i - 1, j - 1))
    if not result:
        raise ValueError("no_valid_pairs")
    return result, output["recognition"], audit


def reserve_cost(request: dict, prices: dict) -> float:
    """Conservatively reserve output cap plus a byte-based input token bound.

    One UTF-8 byte per token plus 1024 framing tokens overestimates these ASCII
    requests. Cache discounts are ignored. No tools/plugins can add charges.
    """
    input_bound = len(json.dumps(request["messages"]).encode()) + 1024
    return input_bound * float(prices["prompt"]) + request["max_tokens"] * float(prices["completion"])


def charged_or_reserved(intent: dict, result: dict | None) -> float:
    """Keep the full reservation whenever billing is unknown, including crashes."""
    cost = None if result is None else result.get("cost_usd")
    if cost is None:
        return intent["reservation_usd"]
    if not isinstance(cost, (float, int)) or not math.isfinite(cost) or cost < 0:
        raise ValueError("Invalid billed cost")
    return float(cost)


def is_gateway_budget_rejection(status: int, body: dict) -> bool:
    """Recognize a definitive rejection before a paid provider generation began."""
    error = body.get("error") or {}
    metadata = error.get("metadata") or {}
    return (status == 402 and error.get("code") == 402
            and metadata.get("reason") == "in_flight_budget_exhausted"
            and "provider_name" in metadata and metadata["provider_name"] is None)
