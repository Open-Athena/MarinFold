import hashlib
import importlib
import json
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def workspace():
    pytest.importorskip("rolloutengine", reason="Requires pinned native environment")
    return importlib.import_module("science_workspace")


def test_staging_makes_exact_solver_bytes_reachable_from_shell_cwd(workspace, tmp_path: Path) -> None:
    source = tmp_path / "installed/input.csv"
    source.parent.mkdir()
    source.write_bytes(b"x,y\n1,2\n")
    cwd = tmp_path / "shell-cwd"
    cwd.mkdir()
    entries = [
        {
            "source": str(source),
            "relative": "nested/input.csv",
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    ]
    # Authored runtime staging program, never model-authored code on the host.
    subprocess.run(
        ["python3", "-c", workspace.STAGE], cwd=cwd, input=json.dumps(entries).encode(), capture_output=True, check=True
    )
    assert (cwd / "nested/input.csv").read_bytes() == b"x,y\n1,2\n"
    assert (cwd / "nested/input.csv").is_symlink() and source.read_bytes() == b"x,y\n1,2\n"


def test_staging_refuses_wrong_existing_alias_without_overwriting(workspace, tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"input")
    cwd = tmp_path / "shell"
    cwd.mkdir()
    (cwd / "input").write_bytes(b"different")
    payload = [{"source": str(source), "relative": "input", "sha256": hashlib.sha256(b"input").hexdigest()}]
    result = subprocess.run(
        ["python3", "-c", workspace.STAGE],
        cwd=cwd,
        input=json.dumps(payload).encode(),
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0 and (cwd / "input").read_bytes() == b"different" and source.read_bytes() == b"input"
