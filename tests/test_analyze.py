"""Tests for result aggregation. Uses temporary JSON, not measured results."""

from __future__ import annotations

import json

import pandas as pd

from analysis.analyze_results import load_summary_frame, write_grouped_summaries


def test_related_tags_land_in_one_csv(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for tag, rate in (("quantization_baseline_fp16", 1.5), ("quantization_bnb_int8", 1.1)):
        payload = {
            "summary": {"experiment_tag": tag, "requests_per_sec": rate},
            "metadata": {"environment": {}, "config": {}},
        }
        (raw / f"{tag}.json").write_text(json.dumps(payload))

    frame = load_summary_frame(raw)
    written = write_grouped_summaries(frame, tmp_path / "processed")

    assert [path.name for path in written] == ["quantization_summary.csv"]
    loaded = pd.read_csv(written[0])
    assert len(loaded) == 2
    assert set(loaded["experiment_tag"]) == {
        "quantization_baseline_fp16",
        "quantization_bnb_int8",
    }
