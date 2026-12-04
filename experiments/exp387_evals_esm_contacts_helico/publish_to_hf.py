"""Package complete reproducible artifacts and publish them to the MarinFold bucket."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREFIX = "hf://buckets/open-athena/MarinFold/data/exp387-esm-contacts-helico"


def main() -> None:
    """Publish small reports, full inputs/predictions, and the selected head/tokenizer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--archive", nargs="*", choices=["inputs", "train_structures", "predictions", "helico_results", "audit", "esmc_predictions"],
                        help="Rebuild only these archives while retaining previously published archives")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/helico_run.json").read_text())
    if manifest["n_targets"] != 305 or manifest["n_samples"] != 1830:
        raise ValueError("Refusing to publish an incomplete comparison")
    training = json.loads((ROOT / "data/training_result.json").read_text())
    checkpoint = ROOT / training["checkpoint"]
    checkpoint_uri = f"hf://buckets/open-athena/MarinFold/checkpoints/{training['wandb_run_name']}/step-{training['best_step']}"
    destination = ROOT / "scratch/publication"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("data", "plots"):
        shutil.copytree(ROOT/name, destination/name, dirs_exist_ok=True)
    shutil.copyfile(ROOT/"README.md", destination/"README.md")
    for path in [*ROOT.glob("*.py"), ROOT/"pyproject.toml", ROOT/"uv.lock", ROOT/"summary_narrative.md"]:
        shutil.copyfile(path, destination/path.name)
    shutil.copyfile(ROOT/"scratch/figure3/ranked_pairs.csv.gz", destination/"figure3_ranked_pairs.csv.gz")
    esmc_result = ROOT / "data/esmc_training_result.json"
    additional_checkpoints = {}
    archives = ["inputs", "train_structures", "predictions", "helico_results", "audit"]
    if esmc_result.exists():
        esmc_training = json.loads(esmc_result.read_text())
        additional_checkpoints["esmc_confind"] = f"hf://buckets/open-athena/MarinFold/checkpoints/{esmc_training['wandb_run_name']}/step-{esmc_training['best_step']}"
        predictions = list((ROOT / "scratch/esmc_predictions").glob("*.npz"))
        if len(predictions) != 305:
            raise ValueError("Refusing to publish incomplete ESM-C predictions")
        archives.append("esmc_predictions")
    selected_archives = archives if args.archive is None else args.archive
    for name in selected_archives:
        with tarfile.open(destination/f"{name}.tar.gz", "w:gz") as archive:
            archive.add(ROOT/"scratch"/name, arcname=name)
    for name in archives:
        if not (destination / f"{name}.tar.gz").is_file():
            raise ValueError(f"Missing publication archive: {name}")
    artifacts = {}
    for path in sorted(destination.rglob("*")):
        if not path.is_file() or path.name=="publication_manifest.json":
            continue
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream,"sha256").hexdigest()
        artifacts[str(path.relative_to(destination))] = {"size": path.stat().st_size,"sha256": checksum}
    publication = {"prefix": PREFIX, "checkpoint": checkpoint_uri, "artifacts": artifacts,
                       "total_bytes": sum(x["size"] for x in artifacts.values())}
    if additional_checkpoints:
        publication["additional_checkpoints"] = additional_checkpoints
    for path in (ROOT/"data/publication_manifest.json",destination/"publication_manifest.json",destination/"data/publication_manifest.json"):
        path.write_text(json.dumps(publication,indent=2)+"\n")
    print(json.dumps({k:v for k,v in publication.items() if k!="artifacts"},indent=2))
    if args.upload:
        subprocess.run(["hf","buckets","sync",str(checkpoint),checkpoint_uri],check=True)
        if additional_checkpoints:
            subprocess.run(["hf", "buckets", "sync", str(ROOT / esmc_training["checkpoint"]),
                            additional_checkpoints["esmc_confind"]], check=True)
        subprocess.run(["hf","buckets","sync",str(destination),PREFIX],check=True)


if __name__ == "__main__":
    main()
