"""Benchmark aggregation fixtures deliberately contain no real detections."""

import json

import pytest

from scripts.extended import MEASURES, SIZES, summarize


def test_summary_and_rescoring(tmp_path):
    for i in [1, 2, 3]:
        for size in SIZES:
            metrics = {
                **dict.fromkeys(MEASURES, i),
                "config": {"size": size, "classes": ["bus"]},
                "weights_sha256": "test",
                "input_sha256": "clip",
                "frames_processed": 2,
                "source": {"fps": 1},
                "backend": "fixture",
                "crossings": 0,
            }
            (tmp_path / f"{i}-{size}.json").write_text(
                json.dumps({"metrics": metrics, "events": []})
            )
    report = summarize(tmp_path)
    assert report["medians"][416]["processing_fps"] == 2
    assert report["accuracy"] == "Accuracy not evaluated"
    labels = [{"time_s": 0.5, "direction": "left_to_right", "class": "bus"}]
    results = summarize(tmp_path, labels)["accuracy"]
    assert len(results) == 9 and all(r["missed"] == 1 for r in results.values())
    metrics["input_sha256"] = "another-clip"
    (tmp_path / "3-640.json").write_text(json.dumps({"metrics": metrics, "events": []}))
    with pytest.raises(ValueError, match="Trials differ"):
        summarize(tmp_path)
