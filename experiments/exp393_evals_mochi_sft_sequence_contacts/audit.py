"""Audit every model-visible request and the complete 60-session run ledger."""

import json
from collections import Counter

import pandas as pd
from transformers import AutoTokenizer

from prepare import ROOT, sha256
from run_sessions import EXPORT, MODEL


def main() -> None:
    root = ROOT / "artifacts/mochi"
    protocol = json.loads((ROOT / "data/protocol.json").read_text())
    assert protocol == json.loads((root / "protocol.json").read_text())
    assert sha256((ROOT / "run_sessions.py").read_bytes()) == protocol["runner_sha256"]
    assert sha256((ROOT / "prompts/var_core.txt").read_bytes()) == protocol["prompt_sha256"]
    assert sha256((ROOT / "data/targets.csv").read_bytes()) == protocol["targets_sha256"]
    sources = json.loads((ROOT / "data/source_manifest.json").read_text())
    for source in sources["files"]:
        assert sha256((ROOT / source["output"]).read_bytes()) == source["output_sha256"]
    for name, digest in protocol["tokenizer_files"].items():
        assert sha256((ROOT / "artifacts/tokenizer" / name).read_bytes()) == digest
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "artifacts/tokenizer", local_files_only=True)
    targets = pd.read_csv(ROOT / "data/targets.csv")
    expected = {f"{row.target}_run{k}" for row in targets.itertuples() for k in range(3)}
    assert {path.parent.name for path in root.glob("*/outcome.json")} == expected
    outcomes = []
    requests = responses = tool_calls = 0
    accession_mentions = []
    for index, row in enumerate(targets.itertuples()):
        prompt = (ROOT / "prompts/var_core.txt").read_text().replace("{ID}", row.anon_id).replace(
            "{SEQUENCE}", row.sequence).replace("{N}", str(round(1.9 * row.L)))
        assert row.target.lower() not in prompt.lower()
        # The pinned native template trims message boundaries. The source task
        # has exactly one final newline; its interior remains byte-identical.
        assert prompt == prompt.strip() + "\n"
        user_section = "<|start_header_id|>user<|end_header_id|>\n" + prompt.strip() + "<|eot_id|>"
        for run in range(3):
            directory = root / f"{row.target}_run{run}"
            assert (directory / "prompt.txt").read_text() == prompt
            messages = json.loads((directory / "messages.json").read_text())
            assert messages[0]["content"] == protocol["system_prompt"]
            assert messages[1]["content"] == prompt
            identity = json.loads((directory / "identity.json").read_text())
            model = next(x for x in identity["data"] if x["id"] == MODEL)
            assert model["root"].endswith(EXPORT)
            outcome = json.loads((directory / "outcome.json").read_text())
            collection = json.loads((directory / "collection.json").read_text())
            for filename in ("contacts.txt", "script.py"):
                if filename + "_sha256" in collection:
                    assert sha256((directory / filename).read_bytes()) == collection[filename + "_sha256"]
                    assert sha256((directory / collection[filename + "_source"]).read_bytes()) == collection[filename + "_sha256"]
            outcome = {**outcome, "status": collection["status"]}
            outcomes.append(outcome)
            assert outcome["stem"] == row.target and outcome["run"] == run
            assert outcome["total_seconds"] >= outcome["elapsed_seconds"] > 0
            assert outcome["seed"] == 393000 + 100 * index + run
            completion_tokens = 0
            for line in (directory / "trace.jsonl").read_text().splitlines():
                event = json.loads(line)
                body = event["body"]
                if event["event"] == "request":
                    requests += 1
                    assert body["model"] == MODEL
                    for key in ("temperature", "top_p", "top_k"):
                        assert body[key] == protocol[key]
                    rendered = event["rendered_prompt"]
                    assert body["prompt"] == tokenizer.encode(rendered, add_special_tokens=False)
                    assert body["prompt"].count(tokenizer.bos_token_id) == 1
                    assert user_section in rendered
                    assert body["seed"] == outcome["seed"] + event["turn"]
                    assert body["max_tokens"] == min(protocol["max_tokens_per_turn"],
                                                     protocol["max_completion_tokens_per_session"] - completion_tokens)
                elif event["event"] == "response":
                    responses += 1
                    completion_tokens += body["usage"]["completion_tokens"]
                    timing = body["metrics"]
                    assert timing["generation_time_ms"] >= 0
                    assert timing["time_to_first_token_ms"] >= 0
                    assert timing["queue_time_ms"] >= 0
                elif event["event"] == "tool_result":
                    tool_calls += 1
                    for target in targets.target:
                        if target.lower() in body["content"].lower():
                            accession_mentions.append({"session": directory.name, "turn": event["turn"], "target": target})
            assert outcome["completion_tokens"] == completion_tokens
            if outcome["status"] == "completed":
                assert outcome["finish_reason"] == "stop"
                assert (directory / "contacts.txt").is_file()
            if len(outcomes) % 10 == 0:
                print(f"Audited {len(outcomes)}/60 sessions ({requests} requests)", flush=True)
    report = {"sessions": len(outcomes), "targets": len(targets), "status_counts": dict(Counter(x["status"] for x in outcomes)),
              "requests": requests, "responses": responses, "tool_calls": tool_calls,
              "prompt_checks": "All 60 saved user messages match exp389 exactly after its original substitutions; "
                               "the pinned native template removes only the single final newline when serializing.",
              "tokenization_checks": "All requests reproduce from pinned template/tokenizer with exactly one BOS.",
              "sampling_checks": "All requests match the frozen generation parameters and per-session token budgets.",
              "checkpoint_checks": "All sessions advertise the same expected step-400407 export.",
              "source_checks": "All selected inputs match their frozen source-manifest hashes.",
              "timing_checks": "Every response includes nonnegative server timing and queue metrics.",
              "target_accession_mentions_in_tool_outputs": accession_mentions,
              "run_quality_retries": 0, "baseline_model_requests": 0}
    (ROOT / "data/run_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
