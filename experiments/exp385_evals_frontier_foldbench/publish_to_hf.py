"""Package public API records and publish to the shared HF bucket."""

import argparse
import hashlib
import subprocess
import tarfile

from huggingface_hub import HfFileSystem

from protocol import ROOT, write_json


def main() -> None:
    """Build an allowlisted archive; upload only when --upload is supplied."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    archive = ROOT / "_scratch/frontier-foldbench-exp385-v1.tar.gz"
    archive.parent.mkdir(exist_ok=True)
    files = sorted([*ROOT.glob("data/*.csv"), *ROOT.glob("data/*.json"), *ROOT.glob("*prompt.txt"),
                    *ROOT.glob("artifacts/*/*/*/*.json"), *ROOT.glob("artifacts/*/*/*/scores.npz"),
                    *ROOT.glob("artifacts/structure/*/*/prediction_ca.pdb"),
                    *ROOT.glob("artifacts/coatl/*/*/prediction_ca.pdb"),
                    *ROOT.glob("artifacts/coatl/*/*/coordinates.npz"),
                    *ROOT.glob("artifacts/coatl/*/*/structure.txt"),
                    *ROOT.glob("artifacts/references/geometry/*"),
                    *ROOT.glob("artifacts/*/*/*/response.txt"),
                    *ROOT.glob("artifacts/gateway_rejections/*/*/*/*.json"),
                    *ROOT.glob("artifacts/gateway_rejections/*/*/*/response.txt"),
                    *ROOT.glob("artifacts/service_failures/*/*/*/*.json"),
                    *ROOT.glob("artifacts/service_failures/*/*/*/response.txt")])
    files = [p for p in files if p.name != "publication_manifest.json"]
    # Credentials are outside this tree and never serialized into requests.
    with tarfile.open(archive, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    published_name = f"frontier-foldbench-exp385-{checksum[:16]}.tar.gz"
    remote = "hf://buckets/open-athena/MarinFold/data/frontier-foldbench-exp385/v1/" + published_name
    manifest = {"archive": published_name, "bytes": archive.stat().st_size,
                "sha256": checksum,
                "files": [str(p.relative_to(ROOT)) for p in files], "public_uri": remote,
                "uploaded": False}
    if args.upload:
        subprocess.run(["hf", "buckets", "cp", str(archive), remote], check=True)
        manifest["uploaded"] = True
        public_hash = hashlib.sha256()
        with HfFileSystem(token=False).open(remote.removeprefix("hf://"), "rb") as source:
            while chunk := source.read(1024 * 1024):
                public_hash.update(chunk)
        if public_hash.hexdigest() != checksum:
            raise ValueError("Anonymous public archive download differs from the uploaded artifact")
        manifest["anonymous_download_verified"] = True
    write_json(ROOT / "data/publication_manifest.json", manifest)
    print(f"{archive} ({manifest['bytes']} bytes); uploaded={manifest['uploaded']}")


if __name__ == "__main__":
    main()
