"""Plot helpers run on synthetic frames. The numbers are not benchmark results."""

from __future__ import annotations

import pandas as pd

from analysis.plot_results import plot_concurrency_vs_throughput


def test_plot_writes_png(tmp_path):
    frame = pd.DataFrame({"concurrency": [1, 2], "requests_per_sec": [1.0, 1.5]})
    assert plot_concurrency_vs_throughput(frame, tmp_path) is True
    assert (tmp_path / "concurrency_vs_throughput.png").is_file()


def test_plot_skips_when_a_column_is_missing(tmp_path):
    frame = pd.DataFrame({"concurrency": [1, 2]})
    assert plot_concurrency_vs_throughput(frame, tmp_path) is False
    assert list(tmp_path.iterdir()) == []
