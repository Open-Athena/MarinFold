"""Verify all Coatl predictions against frozen requests, tokens, geometry and timings."""

import hashlib

import numpy as np
import pandas as pd
from coatl_inference import load_tokenizer, render_prompt
from coatl_inference.tokenizer import StreamParser

from coatl_contacts import make_contact_request, parse_contacts
from coatl_geometry import decode_structure
from protocol import ROOT, digest, parse_response, read_json, write_json
from run_coatl import request_for


def audit_frontier_contacts(attempts: pd.DataFrame) -> int:
    """Verify the shared-parser refactor preserves every usable frontier contact list."""
    valid = attempts[(attempts.stage != "structure") & (attempts.status == "valid")]
    for row in valid.itertuples():
        directory = ROOT / "artifacts" / row.stage / row.stem / row.model.replace("/", "--")
        pairs, recognition, pair_audit = parse_response(read_json(directory / "response.json"), row.model, row.L)
        prediction, result = read_json(directory / "prediction.json"), read_json(directory / "result.json")
        if [list(p) for p in pairs] != prediction["pairs_zero_based"] or recognition != prediction["recognition"]:
            raise ValueError("Frontier prediction changed after the shared-parser refactor")
        if any(result[k] != v for k, v in pair_audit.items()):
            raise ValueError("Frontier pair audit changed after the shared-parser refactor")
    return len(valid)


def main() -> None:
    """Fail on missing/duplicate outputs or mismatches; preserve invalid model outputs."""
    base = read_json(ROOT / "data/coatl_protocol.json")
    direct = read_json(ROOT / "data/coatl_direct_protocol.json")
    amendment = read_json(ROOT / "data/coatl_protocol_amendment.json")
    targets = {t["stem"]: t for t in read_json(ROOT / "data/targets.json")}
    attempts = pd.read_csv(ROOT / "data/attempts.csv")
    frontier_reparse_count = audit_frontier_contacts(attempts)
    counts = attempts[attempts.stage.isin(["cb8", "cb8_round2"])].groupby("stem").model.nunique()
    expected = set(counts[counts == 2].index)
    if set(base["target_stems"]) != expected or set(direct["target_stems"]) != expected or len(expected) != 55:
        raise ValueError("Coatl cohort differs from the 55 frozen paired contact targets")
    for stem in expected:
        if targets[stem]["eval_set"] not in {"eval-val", "eval-denovo"}:
            raise ValueError("Forbidden held-out target")
    source = ROOT / "_scratch/coatl_source"
    for filename, expected_hash in base["model_files_sha256"].items():
        with (source / filename).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected_hash:
            raise ValueError(f"Model/source file changed: {filename}")
    tokenizer = load_tokenizer(source)
    records = []
    jobs = [(stem, "structure") for stem in base["target_stems"]] + direct["job_order"]
    for stem, definition in jobs:
        structure = definition == "structure"
        t = targets[stem]
        arm = "coatl" if structure else "coatl_direct_" + definition
        directory = ROOT / "artifacts" / arm / stem / "Recension--Coatl-1"
        request = request_for(t["input_seq"]) if structure else make_contact_request(t["input_seq"], definition)
        if structure and stem in amendment["targets"]:
            request["structure"] = None
        actual_request = read_json(directory / "request.json")
        if actual_request != request or request["tools"] or request["tool_choice"] != "none":
            raise ValueError(f"Request or tool setting mismatch: {stem}/{definition}")
        if structure:
            expected_hash = (amendment if stem in amendment["targets"] else base)["request_sha256"][stem]
        else:
            expected_hash = direct["request_sha256"][f"{stem}/{definition}"]
        result = read_json(directory / "result.json")
        if digest(request) != expected_hash or result["request_sha256"] != expected_hash:
            raise ValueError(f"Frozen hash mismatch: {stem}/{definition}")
        if result["model"] != base["model"] or result["status"] not in {"valid", "invalid_output"}:
            raise ValueError(f"Model identity or unresolved infrastructure error: {stem}/{definition}")
        tokens = read_json(directory / "tokens.json")
        rendered = render_prompt(tokenizer, request["messages"], channel="final" if structure else "analysis")
        if rendered != tokens["prompt"] or len(tokens["prompt"]) != result["n_input_tokens"]:
            raise ValueError(f"Prompt tokens differ: {stem}/{definition}")
        if len(tokens["generated"]) != result["n_output_tokens"]:
            raise ValueError("Output token count differs")
        if tokenizer.decode(tokens["generated"]) != (directory / "response.txt").read_text():
            raise ValueError("Saved token/text mismatch")
        if not structure:
            parser = StreamParser(tokenizer, channel="analysis")
            for token in tokens["generated"]:
                parser.feed(token)
            messages = parser.finish()
            if messages != read_json(directory / "messages.json"):
                raise ValueError("Saved channel parsing differs")
            tool_call = any(m.get("recipient") for m in messages)
            if tool_call and (result["status"] != "invalid_output" or result["error"] != "tool_call_output"):
                raise ValueError("Tool-call output was not classified as invalid")
            content = "".join(m["content"] for m in messages if m.get("channel") == "final")
            if result["status"] == "invalid_output" and result["finish_reason"] == "stop" and not tool_call:
                try:
                    parse_contacts(content, t["L"])
                except ValueError as exc:
                    if str(exc) != result["error"]:
                        raise ValueError("Failure classification differs") from exc
                else:
                    raise ValueError("Valid direct contacts were classified as invalid")
        if result["status"] == "valid":
            if result["finish_reason"] != "stop":
                raise ValueError("Truncated generation marked valid")
            prediction = read_json(directory / "prediction.json")
            if structure:
                decoded = decode_structure((directory / "structure.txt").read_text(), t["input_seq"])
                with np.load(directory / "coordinates.npz") as saved:
                    if any(not np.array_equal(saved[k], v, equal_nan=True) for k, v in decoded.items()):
                        raise ValueError("Coordinates do not match the raw native angles")
                if not np.array_equal(decoded["ca"], prediction["ca_coordinates"]):
                    raise ValueError("CA JSON differs from decoded angles")
            else:
                pairs, recognition, pair_audit = parse_contacts(content, t["L"])
                if [list(p) for p in pairs] != prediction["pairs_zero_based"] or pair_audit != prediction["audit"]:
                    raise ValueError("Parsed pair list/ranking differs")
                if recognition != prediction["recognition"]:
                    raise ValueError("Recognition disclosure differs")
        timing = read_json(directory / "timing.json")
        if timing["n_residues"] != t["L"] or timing["n_output_tokens"] != result["n_output_tokens"]:
            raise ValueError("Timing metadata differs")
        if timing["model_revision"] != base["revision"] or timing["elapsed_seconds"] <= 0:
            raise ValueError("Missing timing/provenance")
        if not np.isclose(timing["total_seconds"], timing["model_load_seconds"] + timing["request_total_seconds"], atol=.01):
            raise ValueError("Total time does not include the separately captured shared setup")
        if timing["request_total_seconds"] < timing["elapsed_seconds"]:
            raise ValueError("Inference time exceeds request total")
        records.append({"stem": stem, "arm": arm, "status": result["status"], "request_sha256": expected_hash,
                        "elapsed_seconds": timing["elapsed_seconds"]})
    for file, arms, keys in (("coatl_timings.csv", ["coatl"], ["stem"]),
                             ("coatl_direct_timings.csv", ["coatl_direct_cb8", "coatl_direct_native"], ["stem", "mode"])):
        table = pd.read_csv(ROOT / "data" / file)
        if table.duplicated(keys).any() or len(table) != sum(r["arm"] in arms for r in records):
            raise ValueError("Timing CSV has missing or duplicate rows")
        for row in table.to_dict("records"):
            arm = "coatl" if len(arms) == 1 else "coatl_" + row["mode"]
            artifact = read_json(ROOT / "artifacts" / arm / row["stem"] / "Recension--Coatl-1/timing.json")
            if not np.isclose(row["elapsed_seconds"], artifact["elapsed_seconds"], rtol=1e-12):
                raise ValueError("Timing CSV differs from per-input artifact")
    summary = pd.DataFrame(records).groupby(["arm", "status"]).size()
    write_json(ROOT / "data/coatl_integrity_audit.json", {
        "passed": True, "model": base["model"], "revision": base["revision"],
        "n_requests": len(records), "n_structure_requests": 55, "n_direct_contact_requests": 110,
        "n_targets": 55, "eval_test_requests": 0, "additional_openrouter_charges": 0,
        "frontier_contact_predictions_reparsed_unchanged": frontier_reparse_count,
        "statuses": {f"{arm}/{status}": int(count) for (arm, status), count in summary.items()},
        "checks": ["frozen and regenerated request hashes", "sequence-only inputs", "no tools",
                   "model/tokenizer/engine file hashes", "exact prompt and output token/text agreement",
                   "decoded coordinates and direct pair lists", "per-input timing coverage and CSV agreement"],
    })
    print(summary.to_string())


if __name__ == "__main__":
    main()
