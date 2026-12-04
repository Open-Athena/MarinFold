from science_expansion_report import describe_allocated


def test_planned_omissions_never_enter_pass_or_coverage_denominator() -> None:
    rows = [
        {"allocated": "True", "status": "graded", "score": "1", "reward": "1"},
        {"allocated": "True", "status": "graded", "score": "0", "reward": "0.5"},
        {"allocated": "True", "status": "transport_uncertain", "score": "", "reward": ""},
        {"allocated": "False", "status": "not_allocated", "score": "", "reward": ""},
    ]
    r = describe_allocated(rows)
    assert r["allocated"] == 3
    assert r["not_allocated"] == 1
    assert r["graded"] == 2
    assert r["allocated_unscored"] == 1
    assert r["conditional_full_pass_rate"] == 0.5
    assert r["conditional_mean_reward"] == 0.75
    empty = describe_allocated(rows[-1:])
    assert empty["allocated"] == 0
    assert empty["conditional_full_pass_rate"] is None
