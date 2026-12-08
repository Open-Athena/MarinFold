"""Read progress or fetch bounded result files from same-region computation."""

import argparse
import json
from pathlib import Path

import s3fs

HERE = Path(__file__).resolve().parent
BASE = "marin-us-east-02a/MarinFold/exp397_exact_identity_knn_refill"


def main() -> None:
    """Keep the large sequence database in place and retrieve compact evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="full-a01")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--profile", default="cw")
    args = parser.parse_args()
    fs = s3fs.S3FileSystem(profile=args.profile,
                          endpoint_url="https://cwobject.com", config_kwargs={"s3":{"addressing_style":"virtual"}})
    base = BASE + "/" + args.run
    if not fs.exists(base + "/progress.json"):
        print("No worker progress artifact yet")
        return
    with fs.open(base + "/progress.json", "rt") as stream:
        progress = json.load(stream)
    print(json.dumps(dict(stage=progress["stage"], elapsed_seconds=progress["elapsed_seconds"],
                          latest_commands=progress["commands"][-2:]), indent=2))
    if not args.download:
        return
    assert progress["stage"] == "DONE", "Only fetch a complete result set"
    files = [r for r in fs.ls(base, detail=True) if r["type"] == "file" and not r["name"].endswith("global_hits.tsv.gz")]
    size = sum(r["size"] for r in files)
    assert size < 2 * 1024**3, f"Expected compact artifacts; found {size} bytes"
    destination = HERE / "scratch" / args.run
    destination.mkdir(parents=True, exist_ok=True)
    for row in files:
        fs.get_file(row["name"], str(destination / row["name"].rsplit("/", 1)[-1]))
    print(f"Fetched {len(files)} result files, {size:,} bytes; full screening alignments remain on S3")


if __name__ == "__main__":
    main()
