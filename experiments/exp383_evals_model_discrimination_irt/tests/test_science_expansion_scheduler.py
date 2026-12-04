import importlib
from collections import deque

import pytest


def test_only_exact_unscored_advance_closure_is_isolated() -> None:
    pytest.importorskip("rolloutengine", reason="Requires pinned native environment")
    module = importlib.import_module("science_expansion_scheduler")
    record = {
        "status": "infrastructure_failure",
        "failure_class": "GradedRolloutInterrupted",
        "reward": None,
        "full_pass": None,
    }
    chain = [
        {"class": "GradedRolloutInterrupted", "detail": "Rollout interrupted during advance"},
        {"class": "MachineTerminated", "detail": "Machine is closed"},
    ]
    assert module.isolated_backend_failure(record, chain)
    assert not module.isolated_backend_failure({**record, "status": "ledger_failure"}, chain)
    assert not module.isolated_backend_failure({**record, "reward": 0.0}, chain)
    assert not module.isolated_backend_failure(record, chain + [{"class": "ConnectError", "detail": "unknown"}])
    assert not module.isolated_backend_failure(
        record, [{**chain[0], "detail": "Rollout interrupted during grade"}, chain[1]]
    )
    oci = [
        chain[0],
        {
            "class": "GuestHelperFailed",
            "detail": "Iris command failed (126): OCI runtime exec failed: connecting to control server at PID 123: connection refused",
        },
    ]
    assert module.isolated_backend_failure(record, oci)
    assert not module.isolated_backend_failure(
        record, [chain[0], {"class": "GuestHelperFailed", "detail": "arbitrary grader failure"}]
    )


def test_error_only_timeout_never_accepts_any_served_identity_information() -> None:
    pytest.importorskip("rolloutengine", reason="Requires pinned native environment")
    module = importlib.import_module("science_expansion_scheduler")
    record = {"status": "identity_mismatch", "reward": None, "full_pass": None}
    payload = {
        "error": {"code": 504, "message": "The operation was aborted", "metadata": {"error_type": "timeout"}},
        "id": "synthetic-probe-id",
    }
    receipt = {"status": "identity_mismatch", "http_status": 200, "payload": payload}
    assert module.isolated_error_only_timeout(record, receipt)
    for additional in ({"choices": []}, {"model": "wrong_model"}, {"provider": "wrong_provider"}, {"usage": {}}):
        assert not module.isolated_error_only_timeout(record, {**receipt, "payload": {**payload, **additional}})
    assert not module.isolated_error_only_timeout({**record, "reward": 0.0}, receipt)
    assert not module.isolated_error_only_timeout(
        record, {**receipt, "payload": {"id": "synthetic-probe-id", "error": {"code": 402}}}
    )


def test_four_clustered_closures_stop_even_in_first_four_trials() -> None:
    pytest.importorskip("rolloutengine", reason="Requires pinned native environment")
    module = importlib.import_module("science_expansion_scheduler")
    assert not module.closure_rate_stop(deque([True, False, True, False, True], maxlen=20))
    assert module.closure_rate_stop(deque([True] * 4, maxlen=20))
    window = deque([True] * 4, maxlen=20)
    window.extend([False] * 20)
    assert not module.closure_rate_stop(window)
