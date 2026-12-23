import pytest

from visionflow.score import score


def row(t, cls="car", direction="left_to_right"):
    return {"time_s": t, "class": cls, "direction": direction}


def test_global_nearest_both_ways():
    s = score([row(1.3), row(1.1), row(9)], [row(1), row(9.5), row(9.4)])
    assert s["matched"] == 2 and s["missed"] == s["extra"] == 1
    assert s["missed_rows"] == [1] and s["extra_rows"] == [0]
    assert s["precision"] == s["recall"] == s["f1"] == 2 / 3


def test_compatibility_and_boundary():
    s = score([row(1), row(2, "bus"), row(3, "car", "right_to_left")], [row(2), row(2.1), row(3)])
    assert s["matched"] == 1
    assert score([row(0)], [row(1.000001)])["matched"] == 0


def test_tie_break():
    assert score([row(0.9), row(1.1)], [row(1)])["extra_rows"] == [1]
    assert score([row(1)], [row(0.9), row(1.1)])["missed_rows"] == [1]


def test_undefined():
    assert score([], [])["f1"] is None
    assert score([], [row(1)])["precision"] is None
    assert score([row(1)], [])["recall"] is None
    assert score([], [row(1)])["f1"] == 0


def test_invalid():
    with pytest.raises(ValueError):
        score([], [row("NaN")])


def test_count_error_can_hide_incompatible_events():
    result = score([row(1)], [row(1, "bus")])
    assert result["absolute_counting_error"] == 0
    assert result["true_positives"] == 0
    assert result["false_positives"] == result["false_negatives"] == 1
    assert result["f1"] == 0


def test_duplicate_is_extra():
    result = score([row(1.4), row(1.2), row(1.7)], [row(1.2)])
    assert result["absolute_counting_error"] == 2
    assert result["true_positives"] == 1
    assert result["false_positives"] == 2
    assert result["false_negatives"] == 0
    assert result["precision"] == 1 / 3 and result["recall"] == 1 and result["f1"] == 0.5
