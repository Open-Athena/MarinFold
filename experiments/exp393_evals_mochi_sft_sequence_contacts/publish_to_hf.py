"""Archive reproducibility artifacts in the public MarinFold bucket."""

import argparse
import hashlib
import json
import subprocess
import tarfile

from huggingface_hub import HfFileSystem

from prepare import ROOT, sha256

PREFIX = "data/exp393-mochi-sft-sequence-contacts"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    audit = json.loads((ROOT / "data/run_audit.json").read_text())
    if audit["sessions"] != 60:
        raise ValueError("Refusing to publish an incomplete ledger")
    archive = ROOT / "artifacts/exp393-reproducibility.tar.gz"
    paths = [ROOT / "artifacts" / name for name in ("mochi", "baselines/exp389_predictions", "tokenizer",
                                                    "smoke", "smoke-native", "smoke-native-v2")]
    files = [p for path in paths for p in sorted(path.rglob("*"))
             if p.is_file() and ".cache" not in p.parts and not p.is_symlink()]
    files += sorted((ROOT / "data").glob("truth_*.jsonl"))
    files += sorted((ROOT / "data").glob("*.csv"))
    files += sorted(p for p in (ROOT / "data").glob("*.json") if p.name != "publication_manifest.json")
    files += [ROOT / "prompts/var_core.txt"]
    manifest = [{"path": str(path.relative_to(ROOT)), "sha256": sha256(path.read_bytes()),
                 "bytes": path.stat().st_size} for path in files]
    with tarfile.open(archive, "w:gz") as handle:
        for path in files:
            handle.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    archive_digest = sha256(archive.read_bytes())
    destination = f"hf://buckets/open-athena/MarinFold/{PREFIX}/exp393-reproducibility-{archive_digest[:12]}.tar.gz"
    publication = {"artifact": destination, "sha256": archive_digest,
                   "bytes": archive.stat().st_size, "files": manifest, "anonymous_verification": False}
    if args.upload:
        subprocess.run(["hf", "buckets", "cp", str(archive), destination], check=True)
        digest = hashlib.sha256()
        with HfFileSystem(token=False).open(destination.removeprefix("hf://"), "rb") as handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
        if digest.hexdigest() != publication["sha256"]:
            raise ValueError("Anonymous download digest differs")
        publication["anonymous_verification"] = True
    (ROOT / "data/publication_manifest.json").write_text(json.dumps(publication, indent=2) + "\n")
    print(json.dumps({k: v for k, v in publication.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
