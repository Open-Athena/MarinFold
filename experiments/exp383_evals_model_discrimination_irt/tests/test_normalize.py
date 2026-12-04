import json
from pathlib import Path

import httpx
import pytest

from collect import collect_one, export
from normalize import explicit_choice, normalize
from prepare import PROFILE, canonical, sha, write_once
from tests.test_collection import instrument, item, payload


@pytest.mark.parametrize(
    "text,label",
    [
        ('```json\n{"choice":"D"}\n```', "markdown_json_fence"),
        ('```\n{"choice":"D"}\n```', "markdown_json_fence"),
        ("D", "bare_choice_letter"),
        (" D.\n", "bare_choice_letter"),
    ],
)
def test_only_explicit_wrappers(text: str, label: str) -> None:
    result = explicit_choice(text)
    assert result is not None and result[1] == label
    assert json.loads(result[0]) == {"choice": "D"}


@pytest.mark.parametrize("text", ["The answer is D", "A or D", 'analysis D\n{"choice":"D"}', "**D**"])
def test_freeform_answers_are_not_searched(text: str) -> None:
    assert explicit_choice(text) is None


def test_sensitivity_does_not_modify_receipts_or_strict_scores(tmp_path: Path) -> None:
    cohort = canonical([item()])
    p = {"profile": PROFILE, "cohort_sha256": sha(cohort), "panel": [instrument()], "temperature": 0, "top_p": 1}
    write_once(tmp_path / "cohort.json", cohort)
    write_once(tmp_path / "protocol.json", canonical(p))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload(instrument(), '```json\n{"choice":"D"}\n```'))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = collect_one(client, tmp_path, item(), instrument(), p)
    assert record["status"] == "format_failure" and record["score"] is None
    export(tmp_path, [item()], [instrument()], tmp_path / "strict", sha(canonical(p)))
    before = {str(f): f.read_bytes() for f in (tmp_path / "results").glob("*.json")}
    strict = (tmp_path / "strict" / "responses.csv").read_bytes()
    summary = normalize(tmp_path, tmp_path / "strict", tmp_path / "normalized")
    assert summary["converted_by_wrapper"] == {"markdown_json_fence": 1}
    assert summary["model_calls"] == 0
    assert before == {str(f): f.read_bytes() for f in (tmp_path / "results").glob("*.json")}
    assert (tmp_path / "strict" / "responses.csv").read_bytes() == strict
    text = (tmp_path / "normalized" / "responses.csv").read_text()
    assert "PRIVATE_" not in text
    with pytest.raises(ValueError):
        normalize(tmp_path, tmp_path / "strict", tmp_path / "strict")
