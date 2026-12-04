import importlib
from types import SimpleNamespace

import pytest


def test_expansion_rejects_agent_machine_grader_before_lowering() -> None:
    pytest.importorskip("rolloutengine", reason="Requires pinned native environment")
    module = importlib.import_module("science_expansion_prepare")
    task = SimpleNamespace(grader=SimpleNamespace(placement=SimpleNamespace(kind="agent_machine")))
    submission = SimpleNamespace(digest="accepted-version", task=task)
    evidence = SimpleNamespace(
        task_digest="accepted-version",
        lowering_error=None,
        controls=[SimpleNamespace(met=True)],
        solver=[SimpleNamespace(cause=None, grade=SimpleNamespace(status="graded"))],
    )
    workpiece = SimpleNamespace(
        terminal="accepted",
        submission=submission,
        evidence=[evidence],
        decisions=[SimpleNamespace(kind="accept", revert=False)],
    )
    assert module.eligible(workpiece) == "requires_separate_private_verifier"


def test_expansion_allocation_has_exactly100_new_items_and_preserves_ordinals() -> None:
    pytest.importorskip("rolloutengine", reason="Requires pinned native environment")
    module = importlib.import_module("science_expansion")
    cells = module.plan_cells(100, 3830319)
    assert len(cells) == 1320
    assert len(set(cells)) == 1320
    assert {i for i, _ in cells} == set(range(100))
    assert not any(m in (2, 5) for _, m in cells)
    assert sum(m == 12 for _, m in cells) == 20
    for m in module.ACTIVE:
        assert sum(mm == m for _, mm in cells) == (20 if m == 12 else 100)
    assert cells[:14] == [(0, m) for m in module.ACTIVE]
    assert module.REFERENCE == (7, 11, 14)
    assert module.plan_cells(100, 3830319) == cells
