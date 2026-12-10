import importlib
from pathlib import Path

import pytest


def test_continuation_excludes_completed_and_ambiguous_started_cells(tmp_path: Path) -> None:
    pytest.importorskip("rolloutengine", reason="Requires pinned native environment")
    module = importlib.import_module("science_continue")
    (tmp_path / "episode_intents").mkdir()
    (tmp_path / "episodes").mkdir()
    (tmp_path / "episode_intents/i000_m00.json").write_text("{}")
    (tmp_path / "episodes/i000_m00.json").write_text('{"status":"graded"}')
    (tmp_path / "episode_intents/i001_m01.json").write_text("{}")
    # The second started cell has no terminal record. It is NOT a refill target.
    assert module.untouched(tmp_path, 2, 2) == [(0, 1), (1, 0)]
