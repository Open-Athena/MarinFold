"""Apply the documented prefix-coordinate parser uniformly to saved responses."""

import fcntl

from protocol import ROOT, parse_structure_response, read_json, write_json
from run import write_tables


def main() -> None:
    """Preserve first parsing results; never request repairs or use reference coordinates."""
    with (ROOT / "artifacts/runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in sorted((ROOT / "artifacts/structure").glob("*/*/response.json")):
            result = read_json(path.with_name("result.json"))
            if result.get("parser_version") == "ca-v2":
                continue
            intent = read_json(path.with_name("intent.json"))
            result.setdefault("initial_parser_status", result["status"])
            result.setdefault("initial_parser_error", result.get("error"))
            result["parser_version"] = "ca-v2"
            try:
                coords, recognition, audit = parse_structure_response(read_json(path), intent["model"], intent["L"])
            except ValueError as exc:
                result.update({"status": "invalid_output", "error": str(exc)})
            else:
                write_json(path.with_name("prediction.json"), {"ca_coordinates": coords, "recognition": recognition})
                result.update({"status": "valid", "error": None, "n_coordinates": len(coords),
                               "recognition": recognition, **audit})
            write_json(path.with_name("result.json"), result)
        write_tables()


if __name__ == "__main__":
    main()
