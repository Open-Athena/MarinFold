"""Collect saved outputs recursively, as Sergey's original harness does.

Some sessions write the correct file basename directly in /work rather than in
the requested subdirectory. Recover those files without any model call. Original
outcomes remain untouched; a separate collection record documents every change.
Unlike an arbitrary first-file choice, conflicting copies fail explicitly.
"""

import json
import shutil
from pathlib import Path

from prepare import ROOT, sha256


def select_output(work: Path, basename: str) -> Path | None:
    """Return a unique file by basename, rejecting ambiguous conflicting copies."""
    paths = sorted(path for path in work.rglob(basename) if path.is_file() and not path.is_symlink())
    if not paths:
        return None
    if len({sha256(path.read_bytes()) for path in paths}) != 1:
        raise ValueError(f"Conflicting output copies in {work}: {basename}")
    return paths[0]


def main() -> None:
    records = []
    for path in sorted((ROOT / "artifacts/mochi").glob("*/outcome.json")):
        outcome = json.loads(path.read_text())
        directory = path.parent
        record = {"stem": outcome["stem"], "run": outcome["run"], "original_status": outcome["status"],
                  "status": outcome["status"], "contacts_present": False, "script_present": False}
        for suffix, filename, flag in (("contacts.txt", "contacts.txt", "contacts_present"),
                                       ("script.py", "script.py", "script_present")):
            source = select_output(directory / "work", f"{outcome['anon_id']}_{suffix}")
            if source:
                shutil.copyfile(source, directory / filename)
                record[flag] = True
                record[filename + "_source"] = str(source.relative_to(directory))
                record[filename + "_sha256"] = sha256(source.read_bytes())
        if record["status"] == "missing_contacts" and record["contacts_present"]:
            record["status"] = "completed"
        if record["status"] == "infrastructure_error" and outcome["error_type"] == "JSONDecodeError":
            record["status"] = "invalid_tool_call"
        (directory / "collection.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
    (ROOT / "data/output_collection.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Collected {len(records)} sessions without inference; recovered "
          f"{sum(r['original_status'] == 'missing_contacts' and r['status'] == 'completed' for r in records)} directory-placement mismatches.")


if __name__ == "__main__":
    main()
