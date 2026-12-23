"""Sequence-only direct contact requests and parsing for the Coatl comparison."""

import json
import re

from protocol import ROOT, parse_contact_object


def make_contact_request(sequence: str, definition: str) -> dict:
    """Request top-L/2 pairs with explicit no-tools instructions and separate reasoning room."""
    if definition not in {"cb8", "native"}:
        raise ValueError(definition)
    prompt = ROOT / ("cb8_prompt.txt" if definition == "cb8" else "system_prompt.txt")
    indexed = "\n".join(f"{i+1}-{min(i+10, len(sequence))}: {sequence[i:i+10]}" for i in range(0, len(sequence), 10))
    return {
        "messages": [{"role": "system", "content": prompt.read_text()},
                     {"role": "user", "content": f"Sequence length: {len(sequence)}. Number residues from 1.\n"
                      f"Sequence in numbered blocks:\n{indexed}\n\n"
                      f"Predict your top {len(sequence)//2} distinct contact pairs, ranked from most to least confident. "
                      "Every pair is [i,j], with integers 1 <= i < j <= sequence length and j-i >= 6. "
                      "Do not sort by residue number. Return your best predictions even when uncertain. "
                      'Return exactly {"contacts": [[i,j], ...], "recognition": "brief disclosure or none"}. '
                      "No tools, lookup, code execution, citations, or external predictors."}],
        "tools": [], "tool_choice": "none", "definition": definition,
        "reasoning_channel": "analysis", "max_reasoning_tokens": 4096,
        "max_output_tokens": 16 * len(sequence) + 1024,
        "temperature": 0.6, "top_k": 50, "top_p": 1.0, "seed": 42, "n_samples": 1,
    }


def parse_contacts(content: str, length: int) -> tuple[list[tuple[int, int]], str, dict]:
    """Accept a JSON object, optionally fenced; audit only the first requested L/2 entries."""
    text = content.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    elif text.startswith("```\n") and text.endswith("```"):
        text = text[4:-3].strip()
    output = json.loads(text)
    return parse_contact_object(output, length, length // 2)


def extract_final_pairs(content: str, length: int) -> tuple[list[tuple[int, int]], int]:
    """Post-hoc sensitivity: keep complete square-bracket integer pairs in final text.

    This deliberately accepts malformed/truncated JSON and surrounding prose.
    It does not interpret prose, recover unfinished pairs, inspect reasoning, or
    refill invalid/duplicate slots from beyond the first floor(L/2) matches.
    """
    matches = re.findall(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", content)
    pairs = [(int(a), int(b)) for a, b in matches[:length // 2]]
    seen: set[tuple[int, int]] = set()
    valid = []
    for i, j in pairs:
        if not 1 <= i < j <= length or j - i < 6 or (i, j) in seen:
            continue
        seen.add((i, j))
        valid.append((i - 1, j - 1))
    return valid, len(matches)
