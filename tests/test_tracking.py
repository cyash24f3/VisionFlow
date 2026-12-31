import numpy as np

from visionflow.tracking import (
    Detection,
    Track,
    Tracker,
    appearance_histogram,
    iou,
    linear_assign,
)


def box(x, label="car"):
    return Detection((x - 15, 1, x + 15, 21), label, 0.9)


def sequence(xs, band=3):
    track = Track(box(0), 0)
    result = []
    for x in xs:
        track.detection = box(x)
        result.append(track.cross(50, band))
    return result


def test_first_observation():
    assert sequence([50, 60, 61]) == [None] * 3


def test_jitter_including_edges():
    assert sequence([33, 50, 51, 49, 53, 47, 42]) == [None] * 7


def test_both_directions_and_returns():
    assert sequence([40, 60, 65, 40, 60]) == [
        None,
        "left_to_right",
        None,
        "right_to_left",
        "left_to_right",
    ]


def test_dead_band_can_hide_short_crossing():
    assert sequence([44, 52, 46], 3) == [None] * 3
    assert sequence([44, 52, 46], 0) == [None, "left_to_right", "right_to_left"]


def test_missing_and_retired():
    tracker = Tracker()
    tracker.update(0, [box(45)])[1].cross(50, 1)
    assert tracker.update(1, []) == {}
    assert tracker.update(6, [box(55)])[1].cross(50, 1) == "left_to_right"
    assert tracker.update(13, [box(45)])[2].cross(50, 1) is None
    assert 1 not in tracker.active


def test_class_and_id_isolation():
    tracker = Tracker()
    first = tracker.update(1, [box(45), box(55, "truck")])
    for track in first.values():
        track.cross(50, 1)
    second = tracker.update(2, [box(45, "truck"), box(55)])
    assert second[1].cross(50, 1) == "left_to_right"
    assert second[2].cross(50, 1) == "right_to_left"


def test_one_to_one_and_new_run():
    t = Tracker()
    t.update(0, [box(12)])
    assert list(t.update(1, [box(15), box(11)])) == [1, 2]
    assert t.active[1].detection == box(11)
    assert list(Tracker().update(0, [box(100)])) == [1]


def test_overlap():
    assert iou(box(20).box, box(30).box) == 0.5
    assert iou(box(20).box, box(60).box) == 0


def test_pedestrian_profile_preserves_low_overlap_after_twelve_missed_frames():
    tracker = Tracker(track_iou=0.1, max_missing=12)
    tracker.update(0, [box(38, "person")])[1].cross(50, 6)
    assert tracker.update(13, [box(61, "person")])[1].cross(50, 6) == "left_to_right"
    assert list(tracker.update(27, [box(61, "person")])) == [2]


def test_linear_assign_beats_greedy():
    # Greedy takes (0, 0) at cost 0.01 and strands row 1; Hungarian finds total cost 0.90.
    cost = np.array([[0.01, 0.50], [0.40, 0.99]])
    matches, ur, uc = linear_assign(cost, 0.95)
    assert sorted(matches) == [(0, 1), (1, 0)]
    assert ur == [] and uc == []


def test_kalman_and_two_stage_recovery_without_spurious_births():
    tracker = Tracker(track_iou=0.2, max_missing=10, high_conf=0.3, low_conf=0.05)
    for f, x in enumerate([20, 24, 28]):
        vis = tracker.update(f, [Detection((x - 10, 0, x + 10, 40), "person", 0.85)])
        assert list(vis) == [1]
    # Frame 3: target drops to low confidence; unrelated low-conf box must not spawn a track.
    vis = tracker.update(
        3,
        [
            Detection((22, 0, 42, 40), "person", 0.12),
            Detection((200, 0, 220, 40), "person", 0.15),
        ],
    )
    assert list(vis) == [1]
    assert tracker.created == 1


def test_appearance_reid_recovers_occluded_track():
    # Create two distinct synthetic frames with a red person moving right after a 3-frame gap.
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    frame[20:100, 20:50] = (0, 0, 220)  # red in BGR
    tracker = Tracker(track_iou=0.2, max_missing=10, high_conf=0.3, low_conf=0.05, reid_thresh=0.8)
    assert list(tracker.update(0, [Detection((20, 20, 50, 100), "person", 0.9)], frame)) == [1]
    frame2 = np.zeros((120, 240, 3), dtype=np.uint8)
    frame2[20:100, 28:58] = (0, 0, 220)
    assert list(tracker.update(1, [Detection((28, 20, 58, 100), "person", 0.9)], frame2)) == [1]
    # Occlusion for 3 frames, then reappears slightly offset from Kalman prediction with identical color.
    for f in (2, 3, 4):
        assert tracker.update(f, [], frame2) == {}
    frame5 = np.zeros((120, 240, 3), dtype=np.uint8)
    frame5[20:100, 90:120] = (0, 0, 220)
    assert appearance_histogram(frame5, (90, 20, 120, 100)) is not None
    vis = tracker.update(5, [Detection((90, 20, 120, 100), "person", 0.9)], frame5)
    assert list(vis) == [1]
