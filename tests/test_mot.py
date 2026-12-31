import json
from pathlib import Path

import numpy as np
import pytest

from scripts.mot import CASES, SEQUENCES, labels
from scripts.mot_metrics import Gates, Metrics, identity_tp, match, overlaps, summarize

BOX = (0, 0, 10, 10)


def test_box_assignment_maximizes_matches_then_overlap():
    # Taking the 0.99 edge first would strand the second pedestrian.
    assert match(np.array([[0.99, 0.5], [0.6, 0.49]])) == [(0, 1), (1, 0)]
    assert match(overlaps([BOX], [BOX, BOX])) in ([(0, 0)], [(0, 1)])
    assert match(overlaps([], [BOX])) == []
    assert match(overlaps([BOX], [])) == []
    assert match(overlaps([BOX], [(0, 0, 5, 10)])) == [(0, 0)]


def test_fragmented_identity_and_unmatched_boxes():
    result = Metrics()
    for track_id in (40, 40, 41, 41):
        result.update({1: BOX}, {track_id: BOX}, {1: 0.4})
    summary = summarize([result.finish([], [])])
    assert summary["idf1"] == 0.5
    assert summary["f1"] == summary["occluded_recall"] == 1
    assert summary["visible_recall"] is None
    assert summary["event_f1"] is None
    assert summary["crowded_recall"] is None
    assert identity_tp({(1, 1): 9, (1, 2): 8, (2, 1): 8}) == 16
    assert identity_tp({}) == 0


def test_undefined_ratios_and_duplicate_false_positive():
    result = Metrics()
    result.update({1: BOX}, {}, {1: 0.5})
    missing = summarize([result.finish([], [])])
    assert missing["precision"] is None
    assert missing["recall"] == missing["f1"] == missing["idf1"] == 0
    result.update({1: BOX}, {3: BOX, 4: BOX}, {1: 1})
    result.update({}, {3: BOX}, {})
    summary = summarize([result.finish([], [])])
    assert (summary["tp"], summary["fp"], summary["fn"]) == (1, 2, 1)
    assert summary["visible_gt"] == 2


def test_gate_hysteresis_and_sequence_local_counts():
    gate = Gates(50, 10)
    for i, x in enumerate([30, 50, 56, 57, 60, 41], 1):
        gate.update(i, {3: (x - 1, 0, x + 1, 2)})
    assert [event["time_s"] for event in gate.events] == [0.3, 0.5]
    assert [event["direction"] for event in gate.events] == ["left_to_right", "right_to_left"]
    summary = summarize([Metrics().finish(gate.events, []), Metrics().finish([], gate.events)])
    assert summary["actual"] == summary["crossings"] == 2
    assert summary["count_mae"] == 2
    assert summary["event_f1"] == 0


def test_mot_filter_and_coordinate_origin(tmp_path):
    gt = tmp_path / "gt.txt"
    gt.write_text("1,8,1,1,10,10,1,1,0.2\n1,4,2,1,10,10,0,1,1\n1,5,1,1,1,1,1,7,1\n")
    assert labels(gt, 2) == [({8: BOX}, {8: 0.2}), ({}, {})]
    gt.write_text(gt.read_text() * 2)
    with pytest.raises(ValueError, match="Invalid annotation"):
        labels(gt, 2)


def test_published_benchmark_reconciles():
    path = Path(__file__).parents[1] / "ui/src/mot17.json"
    report = json.loads(path.read_text())
    assert report["frames"] == 750
    assert len(report["runs"]) == len(CASES)
    assert set(report["runs"][0]["tracking"]) == {
        "VisionFlow",
        "VisionFlow 0.10",
        "ByteTrack",
        "BoT-SORT",
    }
    for case, run in zip(CASES, report["runs"], strict=True):
        assert (run["model"], run["size"], run["light"]) == case
        assert 0 < run["p50_ms"] <= run["p95_ms"]
        assert [s["sequence"] for s in run["sequences"]] == SEQUENCES
        assert sum(s["frames"] for s in run["sequences"]) == report["frames"]
        for seq, base in zip(run["sequences"], report["runs"][0]["sequences"], strict=True):
            assert seq["sha256"] == base["sha256"]
        for name, summary in run["tracking"].items():
            assert summarize([seq["tracking"][name] for seq in run["sequences"]]) == summary
            assert summary["gt"] == summary["visible_gt"] + summary["occluded_gt"]
            assert summary["actual"] == report["runs"][0]["tracking"]["VisionFlow"]["actual"]


def test_interleaved_measurements_and_queue_evidence():
    root = Path(__file__).parents[1] / "ui/src"
    timing = json.loads((root / "inference.json").read_text())
    assert [(r["model"], r["size"]) for r in timing] == [
        (m, s) for m, s, light in CASES if light == 1
    ]
    for row in timing:
        assert row["calls"] == 150
        assert 0 < row["p50_ms"] <= row["p95_ms"]
        assert sum(row["operators"].values()) == 64
    batches = json.loads((root / "load.json").read_text())
    assert sorted(b["clients"] for b in batches) == sorted([1, 2, 4, 8] * 3)
    for batch in batches:
        assert len(batch["jobs"]) == batch["clients"]
        assert batch["max_active"] == min(2, batch["clients"])
        assert batch["frames_per_s"] == pytest.approx(
            batch["clients"] * 150 / batch["wall_s"], abs=0.01
        )
        for job in batch["jobs"]:
            assert job["created"] <= job["started"] < job["finished"]
            assert job["messages"] > 1
            assert job["frames"] == 150 and job["events"] == 2


def test_locked_selection_and_holdout():
    from scripts.thresholds import DEFAULT, HOLDOUT, VALIDATION, grid, select

    study = json.loads((Path(__file__).parents[1] / "ui/src/thresholds.json").read_text())
    assert set(VALIDATION).isdisjoint(HOLDOUT)
    assert [row["profile"] for row in study["validation"]] == grid()
    assert select(study["validation"]) == study["selected"]
    assert [row["profile"] for row in study["holdout"]] == [DEFAULT, study["selected"]]
    for split, codes in (("validation", VALIDATION), ("holdout", HOLDOUT)):
        for row in study[split]:
            assert set(row["sequences"]) == set(codes)
            assert {
                **summarize(list(row["sequences"].values())),
                "profile": row["profile"],
                "sequences": row["sequences"],
            } == row


def test_ucsd_counts_and_simultaneous_events():
    from scripts.ucsd import expand

    events = expand([[0, 2], [1, 0]])
    assert [e["time_s"] for e in events] == [0, 0.1, 0.1]
    assert [e["direction"] for e in events] == ["right_to_left", "left_to_right", "left_to_right"]
    root = Path(__file__).parents[1] / "ui/src"
    result = json.loads((root / "ucsd.json").read_text())
    assert result["actual"] == 150
    assert result["runs"][0]["images"] == result["runs"][1]["images"]
    assert (
        result["runs"][1]["profile"]
        == json.loads((root / "thresholds.json").read_text())["selected"]
    )
    for row in result["runs"]:
        assert row["matched"] + row["missed"] == result["actual"]
        assert row["matched"] + row["extra"] == row["predicted"]
        assert row["matched"] == sum(d["matched"] for d in row["directions"].values())
        assert row["absolute_counting_error"] == abs(row["predicted"] - result["actual"])


def test_identity_hardware_and_finetune_reports_reconcile():
    root = Path(__file__).parents[1] / "ui/src"
    identity = json.loads((root / "identity.json").read_text())
    assert len(identity["results"]) == 7
    for row in identity["results"]:
        assert {
            **summarize(list(row["sequences"].values())),
            "name": row["name"],
            "profile": row["profile"],
            "sequences": row["sequences"],
        } == row

    hardware = json.loads((root / "hardware.json").read_text())
    assert hardware["frames"] == 30
    assert len(hardware["rows"]) >= 6
    for row in hardware["rows"]:
        assert 0 < row["p50_ms"] <= row["p95_ms"]
        assert row["fps"] == pytest.approx(1000.0 / row["p50_ms"], abs=0.2)

    finetune = json.loads((root / "finetune.json").read_text())
    assert set(finetune["dataset"]["train"]["sequences"]).isdisjoint(finetune["holdout_sequences"])
    assert set(finetune["dataset"]["val"]["sequences"]).isdisjoint(finetune["holdout_sequences"])
    for group in finetune["holdout"].values():
        for row in group.values():
            assert {
                **summarize(list(row["sequences"].values())),
                "profile": row["profile"],
                "sequences": row["sequences"],
            } == row
    if finetune["ucsd"]:
        for row in finetune["ucsd"].values():
            assert row["matched"] + row["missed"] == 150
            assert row["matched"] + row["extra"] == row["predicted"]
