"""Download and verify the exact model/engine files pinned for the Coatl comparison."""

import hashlib
import subprocess

from protocol import ROOT, read_json


def main() -> None:
    """Use the HF CLI with explicit revision and file list, then check every digest."""
    protocol = read_json(ROOT / "data/coatl_protocol.json")
    directory = ROOT / "_scratch/coatl_source"
    subprocess.run(["hf", "download", protocol["model"], *protocol["model_files_sha256"],
                    "--revision", protocol["revision"], "--local-dir", str(directory)], check=True)
    for name, expected in protocol["model_files_sha256"].items():
        with (directory / name).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Pinned Coatl file hash mismatch: {name}")
    print(f"Verified {len(protocol['model_files_sha256'])} pinned files in {directory}")


if __name__ == "__main__":
    main()
