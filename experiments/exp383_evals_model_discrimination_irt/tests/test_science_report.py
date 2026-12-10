from science_report import describe


def test_missing_grade_does_not_become_a_verifier_zero() -> None:
    rows = [
        {"status": "graded", "score": "1", "reward": "1"},
        {"status": "graded", "score": "0", "reward": "0.5"},
        {"status": "transport_uncertain", "score": "", "reward": ""},
    ]
    result = describe(rows)
    assert result["assigned"] == 3
    assert result["graded"] == 2
    assert result["missing"] == 1
    assert result["conditional_full_pass_rate"] == 0.5
    assert result["conditional_mean_reward"] == 0.75
