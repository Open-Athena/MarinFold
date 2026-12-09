"""Publish compact reproducibility artifacts from the completed same-region run."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from prepare import digest

HERE = Path(__file__).resolve().parent
DEST = "hf://buckets/open-athena/MarinFold/data/exp397-exact-knn-refill"


def main() -> None:
    """Stage a hashed public bundle, requiring validated scores before upload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="full-a01")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    data = HERE / "data" / args.run
    assert (data / "validation.json").exists() and (HERE / "plots/summary.pdf").exists()
    stage = HERE / "scratch" / ("publication-" + args.run)
    assert not stage.exists(), "Use a fresh publication directory; do not overwrite an archived bundle"
    stage.mkdir(parents=True)
    for name in ["data", "plots"]:
        shutil.copytree(HERE / name, stage / name)
    for path in sorted(HERE.glob("*.py")) + [HERE / name for name in ["README.md", "REPRODUCE.txt", "pyproject.toml", "uv.lock", "summary_narrative.md"]]:
        shutil.copyfile(path, stage / path.name)
    (stage / "runtime").mkdir()
    for name in ["pyproject.toml", "uv.lock"]:
        shutil.copyfile(HERE / "runtime" / name, stage / "runtime" / name)
    shutil.copyfile(HERE / "scratch/inputs.tar.gz", stage / "inputs.tar.gz")
    cache = HERE / "scratch" / args.run
    dest = stage / "scratch" / args.run
    dest.mkdir(parents=True)
    for path in cache.iterdir():
        if path.is_file():
            shutil.copyfile(path, dest / path.name)
    shutil.copytree(cache / "scores", dest / "scores")
    manifest = {str(p.relative_to(stage)):dict(bytes=p.stat().st_size, sha256=digest(p)) for p in stage.rglob("*") if p.is_file()}
    size = sum(r["bytes"] for r in manifest.values())
    assert size < 2 * 1024**3
    (stage / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(manifest)} files, {size:,} bytes in {stage}")
    if args.upload:
        subprocess.run(["hf", "buckets", "sync", str(stage), DEST + "/" + args.run, "--no-delete", "--quiet"], check=True)


if __name__ == "__main__":
    main()
