"""Reapply the documented pilot parser correction to saved responses, without API calls."""

import argparse
import fcntl

from protocol import ROOT, parse_response, read_json, write_json
from run import write_tables


def main() -> None:
    """Update derived parsing fields, preserving original status and physical request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with (ROOT / "artifacts/runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in sorted((ROOT / "artifacts").glob("*/*/*/response.json")):
            if path.relative_to(ROOT / "artifacts").parts[0] not in {"pilot", "round2", "cb8"}:
                continue
            result_path = path.with_name("result.json")
            result = read_json(result_path)
            if result.get("parser_version") == 3:
                continue
            intent = read_json(path.with_name("intent.json"))
            result.setdefault("initial_parser_status", result["status"])
            result.setdefault("initial_parser_error", result.get("error"))
            result["parser_version"] = 3
            try:
                pairs, recognition, audit = parse_response(read_json(path), intent["model"], intent["L"])
            except ValueError as exc:
                result.update({"status": "invalid_output", "error": str(exc)})
            else:
                write_json(path.with_name("prediction.json"), {"pairs_zero_based": pairs, "recognition": recognition})
                result.update({"status": "valid", "error": None, "n_contacts": len(pairs),
                               "recognition": recognition, "strict_pair_compliance": len(pairs) == audit["raw_pair_count"], **audit})
            write_json(result_path, result)
        write_tables()


if __name__ == "__main__":
    main()
