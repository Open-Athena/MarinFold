"""Fetch public provider metadata only; never invoke a model or read credentials."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from prepare import canonical, make_panel, write_once


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=Path(__file__).with_name("panel_selection.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)

    def fetch(row: dict) -> None:
        response = httpx.get("https://openrouter.ai/api/v1/models/" + row["model"] + "/endpoints", timeout=60)
        response.raise_for_status()
        path = args.output / ("irt-prices-" + row["model"].replace("/", "--") + ".json")
        write_once(path, canonical(response.json()))

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(fetch, selection))
    panel = make_panel(selection, args.output)
    print(json.dumps({"quoted_routes": len(panel), "completion_allowance": 16384, "paid_calls": 0}))


if __name__ == "__main__":
    main()
