"""Freeze a larger completion allowance after the pilot's observed truncations."""

import argparse

from protocol import MODEL_SPECS, ROOT, digest, make_request, read_json, write_json


def main() -> None:
    """Change only the output ceiling; preserve prompts, models, routes and order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-tokens", type=int, default=65536)
    args = parser.parse_args()
    if not 32768 <= args.max_tokens <= 128000:
        raise ValueError("Output limit must lie within both models' published capacity")
    destination = ROOT / "data/round2_protocol.json"
    if destination.exists():
        raise FileExistsError("Round 2 protocol is already frozen")
    if list((ROOT / "artifacts/round2").glob("*/*/intent.json")):
        raise ValueError("Cannot change a protocol after dispatch")
    protocol = read_json(ROOT / "data/protocol.json")
    targets = read_json(ROOT / "data/targets.json")
    expected = sum(t["stage"] == "pilot" for t in targets) * len(MODEL_SPECS)
    results = list((ROOT / "artifacts/pilot").glob("*/*/result.json"))
    if len(results) != expected or any(read_json(p)["status"] not in {"valid", "invalid_output"}
                                      or read_json(p).get("error") == "in_band_api_error" for p in results):
        raise ValueError("Finish pilot recovery before freezing round 2")
    protocol = {
        **protocol, "version": 2, "max_tokens": args.max_tokens,
        "amendment": "Increase shared completion ceiling following pilot truncation; no accuracy-based prompt/model/target selection. Report rounds separately.",
        "request_sha256": {t["stem"]: {m: digest(make_request(t["input_seq"], m, args.max_tokens))
                                        for m in MODEL_SPECS}
                           for t in targets if t["stage"] == "round2"},
    }
    write_json(destination, protocol)
    print(f"Round 2 frozen: {len(protocol['request_sha256'])} targets, {args.max_tokens} tokens, $100 cap")


if __name__ == "__main__":
    main()
