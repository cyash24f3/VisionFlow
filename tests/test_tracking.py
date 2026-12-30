from visionflow.tracking import Detection, Track, Tracker, iou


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
